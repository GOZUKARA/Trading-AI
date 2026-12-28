; Inno Setup 6: XauAI-Setup.exe (kullanıcı başına kurulum, yönetici izni gerekmez)
[Setup]
AppId={{8F6C3D52-5B9E-4C1A-9E55-3B1C7A2D9E10}
AppName=XAU AI Asistan
AppVersion=0.1.0
DefaultDirName={autopf}\XauAI
DefaultGroupName=XAU AI
OutputDir=installer_out
OutputBaseFilename=XauAI-Setup
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes

[Tasks]
Name: "desktopicon"; Description: "Masaüstü kısayolu oluştur"

[Files]
Source: "dist\XauAI\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\XAU AI"; Filename: "{app}\XauAI.exe"
Name: "{autodesktop}\XAU AI"; Filename: "{app}\XauAI.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\XauAI.exe"; Description: "XAU AI'yi başlat"; Flags: nowait postinstall skipifsilent
