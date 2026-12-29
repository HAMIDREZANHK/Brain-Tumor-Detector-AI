; Inno Setup 6 Script for Brain Tumor Detector v2.0 (React Native + TypeScript + ONNX)
#define MyAppName "سامانه هوشمند تشخیص تومور مغزی v2"
#define MyAppNameEn "BrainTumorDetector v2"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "Brain Tumor AI Research Team"
#define MyAppExeName "BrainTumorDetector_v2.exe"

[Setup]
AppId={{7F6B4E21-9C4D-4A8E-B51F-2E9D1C3A8F20}
AppName={#MyAppNameEn}
AppVersion={#MyAppVersion}
AppVerName={#MyAppNameEn} ({#MyAppVersion})
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\BrainTumorDetector_v2
DefaultGroupName={#MyAppNameEn}
AllowNoIcons=yes
OutputDir=C:\Download\brain_tumor\releases
OutputBaseFilename=BrainTumorDetector_v2.0_Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppNameEn}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "C:\Download\brain_tumor\v2_react_native_ts\win_dist\BrainTumorDetector_v2\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppNameEn}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppNameEn}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppNameEn}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppNameEn}"; Flags: nowait postinstall skipifsilent
