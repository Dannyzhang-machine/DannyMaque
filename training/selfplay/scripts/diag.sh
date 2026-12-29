#!/usr/bin/env bash
# 服务器脚本共用的诊断函数（source 进来用，不单独执行）：
#   diag_init <目录>                    记录环境（驱动、CUDA、内核、core 设置、Python 与 torch 版本、git 提交）
#   diag_run <名字> <日志> <命令...>     后台跑命令，同时用 mjselfplay.resmon 每 RES_INTERVAL 秒（默认 2）采样它的 CPU / 内存 / GPU；
#                                        进程被信号杀掉（段错误、abort、OOM）时收集诊断：日志尾部、dmesg、core 文件的调用栈（有 gdb 时）。
#                                        返回命令的退出码
#   diag_gdb <名字> <日志> <程序> <参数...>
#                                        在 gdb 里跑程序：崩溃那一刻直接打出所有线程的原生调用栈（不需要 core 文件），用于复现段错误；
#                                        DIAG_TIMEOUT（例如 45m）限时。没有 gdb 时退回 diag_run
# Python 进程统一打开 faulthandler（PYTHONFAULTHANDLER=1）：崩溃时所有线程的 Python 栈写进各自的日志；
# 训练、采集进程另外在 <输出目录>/trace/ 下写 mjselfplay.trace 的诊断（函数耗时、线程栈采样、内存快照）。
# 需要调用方先设好 PY。

diag_init() {
    DIAG=$1
    mkdir -p "$DIAG"
    export PYTHONFAULTHANDLER=1 RUST_BACKTRACE=1
    # 对局推理默认用 CUDA Graph。之前为排查段错误设过 MJ_NO_CUDA_GRAPH=1，根因已查清（mimalloc，libriichi 补丁 4），
    # 关掉图会让对局 / 推演线程都在 Python 里逐层发小内核、互相抢 GIL（rl_v4：对局线程只有约 20% 时间在跑）。
    # 确实要关时设 MJ_KEEP_NO_CUDA_GRAPH=1
    if [ -n "${MJ_NO_CUDA_GRAPH:-}" ] && [ -z "${MJ_KEEP_NO_CUDA_GRAPH:-}" ]; then
        echo "注意：环境里有 MJ_NO_CUDA_GRAPH=$MJ_NO_CUDA_GRAPH，已取消（重新打开 CUDA Graph）"
        unset MJ_NO_CUDA_GRAPH
    fi
    PY_EXE=$($PY -c "import sys, os; print(os.path.realpath(sys.executable))")
    {
        echo "== $(date '+%F %T')  $(hostname)"
        uname -a
        echo "core_pattern: $(cat /proc/sys/kernel/core_pattern 2>/dev/null)；ulimit -c: $(ulimit -c)（硬限制 $(ulimit -Hc)）"
        echo "gdb: $(command -v gdb || echo 无)；coredumpctl: $(command -v coredumpctl || echo 无)"
        lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|NUMA" || true
        free -g || true
        df -h . | tail -1
        nvidia-smi --query-gpu=index,name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current,power.limit,clocks.max.sm \
            --format=csv || true
        $PY - <<'PYEOF'
import sys, platform, torch
print("python", sys.version.split()[0], platform.libc_ver())
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i}", p.name, f"{p.total_memory / 2**30:.1f} GB", f"sm {p.major}.{p.minor}")
PYEOF
        git log -1 --oneline 2>/dev/null || true
        git status --short 2>/dev/null | head -20 || true
        env | grep -E "^(MJ_|MALLOC_|RAYON_|CUDA_|OMP_|PYTHON)" | sort || true
    } > "$DIAG/env.txt" 2>&1
}

diag_crash() {
    local name=$1 pid=$2 rc=$3 log=$4
    local out
    out="$DIAG/crash_${name}_$(date '+%Y%m%d_%H%M%S').txt"
    {
        local sig=$((rc - 128))
        echo "== $name（pid $pid）退出码 $rc：信号 $sig（$(kill -l "$sig" 2>/dev/null)）  $(date '+%F %T')"
        echo "--- 日志最后 120 行（faulthandler 的 Python 栈在这里）"
        tail -120 "$log"
        echo "--- dmesg / 内核日志（段错误地址、OOM killer）"
        { dmesg 2>/dev/null || journalctl -k -n 40 --no-pager 2>/dev/null; } | tail -40
        echo "--- core_pattern: $(cat /proc/sys/kernel/core_pattern 2>/dev/null)"
        local core=""
        if command -v coredumpctl >/dev/null 2>&1; then
            coredumpctl info "$pid" --no-pager 2>&1 | head -200
            coredumpctl dump "$pid" -o "$DIAG/core.$pid" >/dev/null 2>&1 && core="$DIAG/core.$pid"
        fi
        if [ -z "$core" ]; then
            core=$(ls -t core."$pid" core /var/lib/apport/coredump/*."$pid".* 2>/dev/null | head -1 || true)
        fi
        if [ -n "$core" ] && command -v gdb >/dev/null 2>&1; then
            echo "--- gdb 调用栈（$core）"
            gdb -batch -ex "info threads" -ex "thread apply all bt 40" "$PY_EXE" "$core" 2>&1 | head -3000
            rm -f "$DIAG/core.$pid"  # core 文件可能有几十 GB，只留调用栈
        else
            echo "没有 core 文件（$core）或没有 gdb：原生调用栈拿不到，只有上面日志里 faulthandler 的 Python 栈"
        fi
    } > "$out" 2>&1
    echo "[$(date '+%F %T')] $name 崩溃（退出码 $rc），诊断写在 $out"
}

diag_run() {
    local name=$1 log=$2
    shift 2
    "$@" >> "$log" 2>&1 &
    local pid=$!
    $PY -m mjselfplay.resmon sample --pid "$pid" --out "$DIAG/res_${name}.jsonl" --interval "${RES_INTERVAL:-2}" \
        >> "$DIAG/resmon.log" 2>&1 &
    local mon=$!
    local rc=0
    wait "$pid" || rc=$?
    kill "$mon" 2>/dev/null || true
    wait "$mon" 2>/dev/null || true
    if [ "$rc" -ge 128 ]; then
        diag_crash "$name" "$pid" "$rc" "$log"
    fi
    return "$rc"
}

diag_gdb() {
    local name=$1 log=$2
    shift 2
    if ! command -v gdb >/dev/null 2>&1; then
        echo "[$(date '+%F %T')] 没有 gdb：$name 直接运行（崩溃时只有 faulthandler 的 Python 栈）" | tee -a "$log"
        local rc0=0
        diag_run "$name" "$log" ${DIAG_TIMEOUT:+timeout --kill-after=60 "$DIAG_TIMEOUT"} "$@" || rc0=$?
        return "$rc0"
    fi
    # CUDA 与 Python 运行时自己会用到的几个信号不停下；SIGSEGV / SIGABRT / SIGBUS 停下后打出全部线程的栈再退出
    local exe=$1
    shift
    # DIAG_TIMEOUT（例如 45m）：到时把 gdb 连同被调试的进程一起结束
    ${DIAG_TIMEOUT:+timeout --kill-after=60 "$DIAG_TIMEOUT"} gdb -batch -return-child-result \
        -ex "set pagination off" -ex "handle SIGPIPE nostop noprint pass" -ex "handle SIGUSR1 nostop noprint pass" \
        -ex "handle SIG32 nostop noprint pass" -ex "handle SIG33 nostop noprint pass" -ex "handle SIGCHLD nostop noprint pass" \
        -ex run -ex "echo \n==== gdb：进程停下时的线程与调用栈（正常结束时为空）====\n" -ex "info threads" \
        -ex "thread apply all bt 40" --args "$exe" "$@" >> "$log" 2>&1
    local rc=$?
    if grep -qE "received signal SIG(SEGV|ABRT|BUS|FPE|ILL)" "$log"; then
        cp "$log" "$DIAG/crash_${name}_gdb.txt"
        echo "[$(date '+%F %T')] $name 在 gdb 里崩溃，调用栈：$DIAG/crash_${name}_gdb.txt"
    fi
    return "$rc"
}
