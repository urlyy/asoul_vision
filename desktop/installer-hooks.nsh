!define ASOUL_SETUP_LOG_DIR "$LOCALAPPDATA\io.github.urlyy.asoul-vision\logs"
Var AsoulSetupPhase

ShowInstDetails show

!macro ASOUL_SETUP_LOG line
  Push $0
  CreateDirectory "${ASOUL_SETUP_LOG_DIR}"
  FileOpen $0 "${ASOUL_SETUP_LOG_DIR}\setup.log" a
  ${IfNot} ${Errors}
    FileSeek $0 0 END
    FileWriteUTF16LE /BOM $0 "${line}$\r$\n"
    FileClose $0
  ${EndIf}
  Pop $0
  ClearErrors
!macroend

; This section precedes Tauri's WebView2 section.
Section "-Initialize setup log"
  StrCpy $AsoulSetupPhase "Startup checks / WebView2"
  ${GetTime} "" "L" $R0 $R1 $R2 $R3 $R4 $R5 $R6
  !insertmacro ASOUL_SETUP_LOG "[$R2-$R1-$R0 $R4:$R5:$R6] Starting setup"
  !insertmacro ASOUL_SETUP_LOG "Install directory: $INSTDIR"
SectionEnd

!macro NSIS_HOOK_PREINSTALL
  StrCpy $AsoulSetupPhase "Copy files and register app"
  !insertmacro ASOUL_SETUP_LOG "WebView2 check finished. Installing ${PRODUCTNAME} ${VERSION}."
!macroend

!macro NSIS_HOOK_POSTINSTALL
  !insertmacro ASOUL_SETUP_LOG "Installation completed."
!macroend

Function .onInstFailed
  !insertmacro ASOUL_SETUP_LOG "Installation stopped. Phase: $AsoulSetupPhase"
  MessageBox MB_OK|MB_ICONEXCLAMATION "安装未完成。请查看日志：$\r$\n${ASOUL_SETUP_LOG_DIR}\setup.log" /SD IDOK
FunctionEnd
