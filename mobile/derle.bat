@echo off
rem Android release APK derler. Kullanim: derle.bat x86_64   (emulator)
rem                                       derle.bat arm64-v8a (gercek telefon)
rem Cikti: android\app\build\outputs\apk\release\app-release.apk
if "%~1"=="" (echo Kullanim: derle.bat x86_64 ^| arm64-v8a & exit /b 1)
cd /d "%~dp0android"
set NoDefaultCurrentDirectoryInExePath=
set "JAVA_HOME=C:\Program Files\Android\Android Studio\jbr"
set "ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk"
call .\gradlew.bat assembleRelease -PreactNativeArchitectures=%1 --no-daemon "-Dorg.gradle.jvmargs=-Xmx4g -XX:MaxMetaspaceSize=1g" --console=plain
echo cikis: %ERRORLEVEL%
