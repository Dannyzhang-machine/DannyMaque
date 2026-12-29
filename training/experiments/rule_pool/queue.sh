#!/bin/bash
# 排队训练：bash queue.sh PY GPU TARGET LINE...  每条线练到第 TARGET 轮，再换下一条。
# LINE 后面带 +：等 runs/trial/LINE 跑完两轮，从它接着练。重跑同一条命令即续训。
# 暂停：touch runs/STOP，当前这一轮做完、存好断点后停下。
cd "$(dirname "$0")"; PY=$1; GPU=$2; TARGET=$3; shift 3
say() { echo "$(date '+%F %T') gpu$GPU $*"; }
at() { [ -f "$1/last.pt" ] && "$PY" -c "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['iteration'])" "$1/last.pt" || echo 0; }
# 等这张卡空出来，也不和别人的任务抢
idle() { while pgrep -f "^bash trial.sh $PY $GPU " >/dev/null || [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 500 ]; do sleep 20; done; }
for item in "$@"; do
  line=${item%+}; out=runs/$line; fails=0
  if [ "$item" != "$line" ] && [ ! -d "$out" ]; then
    until grep -q "exit" "runs/trial/$line/exit.log" 2>/dev/null; do sleep 15; done
    if ! grep -q "exit 0" "runs/trial/$line/exit.log"; then say "$line 试跑失败，跳过"; continue; fi
    cp -r "runs/trial/$line" "$out.part" && mv "$out.part" "$out"
  fi
  while n=$(at "$out"); [ "$n" -lt "$TARGET" ]; do
    [ -e runs/STOP ] && { say "已暂停"; exit 0; }
    idle; say "$line 从第 $n 轮开始"
    bash run.sh "$PY" "$GPU" "$line" "$out" --max-iters $((TARGET - n)) --stop-file runs/STOP; code=$?
    [ $code = 77 ] && { say "$line 等待快照同步"; break; }
    if [ $code != 0 ] && [ $code != 75 ] && [ $code != 76 ]; then
      fails=$((fails + 1)); [ $fails -ge 4 ] && { say "$line 连续失败，跳过"; break; }; sleep 60
    fi
  done
  if [ "$(at "$out")" -ge "$TARGET" ]; then cp "$out/last.pt" "$out/final_it$(printf %05d "$TARGET").pt"; say "$line 完成 $TARGET 轮"; fi
done
say "队列结束"
