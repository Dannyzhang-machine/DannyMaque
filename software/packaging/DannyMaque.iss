; Inno Setup 6 script for DannyMaque (赤枢) Windows Installer
; Build command:
;   ISCC.exe /DAppVersion=1.0.0 software\packaging\DannyMaque.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

#define AppName "赤枢 · DannyMaque"
#define AppExeName "DannyMaque.exe"
#define AppPublisher "Dannyzhang-machine (DannyMaque)"
#define AppURL "https://github.com/Dannyzhang-machine/DannyMaque"

[Setup]
AppId={{7B6F5C4E-8E91-4C8B-B69D-2C113A441F9A}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}/releases
DefaultDirName={localappdata}\DannyMaque
DefaultGroupName=赤枢 · DannyMaque
AllowNoIcons=yes
LicenseFile=LICENSE.txt
OutputDir=..\dist
OutputBaseFilename=DannyMaque-Setup-v{#AppVersion}
SetupIconFile=..\icons\icon.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\app\{#AppExeName}
UninstallDisplayName={#AppName} {#AppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式（管理员模式，WinDivert 推荐）"; GroupDescription: "快捷方式："
Name: "desktopicon_normal"; Description: "创建普通桌面快捷方式（浏览器代理模式）"; GroupDescription: "快捷方式："; Flags: unchecked

[Files]
; Core release desktop binary & signed WinDivert 2.2.2 driver
Source: "..\target\release\chishu.exe"; DestDir: "{app}\app"; DestName: "DannyMaque.exe"; Flags: ignoreversion
Source: "..\runtime\windivert\WinDivert.dll"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "..\runtime\windivert\WinDivert64.sys"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "..\runtime\windivert\WinDivert.dll"; DestDir: "{app}\runtime\windivert"; Flags: ignoreversion
Source: "..\runtime\windivert\WinDivert64.sys"; DestDir: "{app}\runtime\windivert"; Flags: ignoreversion
Source: "..\runtime\windivert\LICENSE"; DestDir: "{app}\runtime\windivert"; Flags: ignoreversion

; Clean release config (preserved across upgrades if user customized it)
Source: "config.release.toml"; DestDir: "{app}\configs"; DestName: "config.toml"; Flags: onlyifdoesntexist uninsneveruninstall

; Bundled self-trained models (NiuDaoXiaoShi series: policy + Saint3 + V_h + GRP)
Source: "..\Model\checkpoint\NiuDaoXiaoShi_v1.pt"; DestDir: "{app}\Model\checkpoint"; Flags: ignoreversion
Source: "..\Model\checkpoint\NiuDaoXiaoShi_Saint3_v1.pt"; DestDir: "{app}\Model\checkpoint"; Flags: ignoreversion
Source: "..\Model\checkpoint\NiuDaoXiaoShi_Situation_Vh.pt"; DestDir: "{app}\Model\checkpoint"; Flags: ignoreversion
Source: "..\Model\checkpoint\NiuDaoXiaoShi_Prior_GRP.pt"; DestDir: "{app}\Model\checkpoint"; Flags: ignoreversion

; Bot runtime + standalone inference_lib (no private training repo required)
Source: "..\mjai_bot\example\bot.py"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\chishu_models.py"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\mortal_engine.py"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\mortal_model.py"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\openvino_engine.py"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\libriichi.pyd"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\manifest.toml"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\pyproject.toml"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\uv.lock"; DestDir: "{app}\mjai_bot\example"; Flags: ignoreversion
Source: "..\mjai_bot\example\inference_lib\*"; DestDir: "{app}\mjai_bot\example\inference_lib"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc"

; Launchers & setup scripts
Source: "..\启动赤枢.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\启动赤枢（管理员）.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\安装证书.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\打开雀魂（经赤枢）.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "初始化推理环境.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\scripts\setup-model.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion

; Licenses & documentation
Source: "LICENSE.txt"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "THIRD_PARTY.public.md"; DestDir: "{app}"; DestName: "THIRD_PARTY.md"; Flags: ignoreversion
Source: "使用说明.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs
Source: "..\icons\icon.ico"; DestDir: "{app}\icons"; Flags: ignoreversion

[Icons]
Name: "{group}\赤枢 · DannyMaque（管理员，推荐）"; Filename: "{app}\启动赤枢（管理员）.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\icons\icon.ico"
Name: "{group}\赤枢 · DannyMaque（普通启动）"; Filename: "{app}\启动赤枢.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\icons\icon.ico"
Name: "{group}\1. 初始化 Python 推理环境"; Filename: "{app}\初始化推理环境.cmd"; WorkingDir: "{app}"
Name: "{group}\2. 安装本地 CA 证书"; Filename: "{app}\安装证书.cmd"; WorkingDir: "{app}"
Name: "{group}\打开雀魂网页版（经赤枢代理）"; Filename: "{app}\打开雀魂（经赤枢）.cmd"; WorkingDir: "{app}"
Name: "{group}\卸载 赤枢 · DannyMaque"; Filename: "{uninstallexe}"
Name: "{autodesktop}\赤枢 · DannyMaque（管理员）"; Filename: "{app}\启动赤枢（管理员）.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\icons\icon.ico"; Tasks: desktopicon
Name: "{autodesktop}\赤枢 · DannyMaque"; Filename: "{app}\启动赤枢.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\icons\icon.ico"; Tasks: desktopicon_normal

[Run]
Filename: "{app}\初始化推理环境.cmd"; Description: "立即初始化 Python 推理环境（需本机已装 Python + PyTorch）"; Flags: postinstall shellexec skipifsilent unchecked
Filename: "{app}\启动赤枢（管理员）.cmd"; Description: "启动 赤枢 · DannyMaque（管理员模式）"; Flags: postinstall shellexec skipifsilent unchecked
