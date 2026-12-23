; Installateur Windows. Construction : ISCC /DVersion=13.2.2 installateur\plan_experience.iss
; Installe pour l'utilisateur seul : aucun droit d'administrateur n'est demandé.
#ifndef Version
  #error Donnez la version avec /DVersion=
#endif
[Setup]
AppId={{6E0B5C5A-3C1B-4B0E-9C39-7A1C5E1F1300}
AppName=Plan d'Expérience
AppVersion={#Version}
AppVerName=Plan d'Expérience {#Version}
DefaultDirName={autopf}\Plan Experience
DefaultGroupName=Plan d'Expérience
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AppMutex=PlanExperienceTisserand
SetupIconFile=logo.ico
UninstallDisplayIcon={app}\PlanExperience.exe
UninstallDisplayName=Plan d'Expérience
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=Installer-Plan-Experience-{#Version}
[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
[Tasks]
Name: "bureau"; Description: "Créer une icône sur le bureau"
[InstallDelete]
; Une mise à jour ne doit pas laisser d'anciens fichiers.
Type: filesandordirs; Name: "{app}\_internal"
[Files]
Source: "..\dist\PlanExperience\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{autoprograms}\Plan d'Expérience"; Filename: "{app}\PlanExperience.exe"
Name: "{autodesktop}\Plan d'Expérience"; Filename: "{app}\PlanExperience.exe"; Tasks: bureau
[Run]
Filename: "{app}\PlanExperience.exe"; Description: "Ouvrir Plan d'Expérience"; Flags: nowait postinstall skipifsilent
; Les études restent dans Documents : la désinstallation n'y touche pas.
