# SafeMate 8단계 설치 시작 파일 (install_safemate.cmd가 실행)
#
# 핵심 요약
# - 64비트 Python 3.14만 찾거나 준비하고, 나머지 설치는 safemate_install.py에 맡긴다.
# - 이미 설치된 Python을 먼저 쓴다. 없을 때만 내용을 보여 주고 동의를 받아 현재 사용자용으로 추가 설치한다(기존 Python은 그대로 둠).
# - 받은 파일은 크기와 Python Software Foundation의 서명이 맞을 때만 실행한다. PATH를 바꾸지 않고 관리자 권한을 요구하지 않는다.
# - py 명령과 WindowsApps의 python은 동의 없이 Python을 설치할 수 있어 쓰지 않는다.
param([switch]$Check, [switch]$FindOnly, [switch]$LoadOnly)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch { }
$SafeMateRoot = $PSScriptRoot

# %% 1. Python 찾기
function Get-PythonCandidates {
    # 설치 기록(레지스트리), 기본 설치 위치, PATH 순서로 찾는다. 읽기만 한다.
    $found = @()
    foreach ($base in 'HKCU:\Software\Python', 'HKLM:\Software\Python') {
        foreach ($key in @(Get-ChildItem -Path "$base\*\*\InstallPath" -ErrorAction SilentlyContinue)) {
            $exe = $key.GetValue('ExecutablePath')
            if (-not $exe -and $key.GetValue('')) { $exe = Join-Path $key.GetValue('') 'python.exe' }
            $found += $exe
        }
    }
    if ($env:LOCALAPPDATA) { $found += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe' }
    $found += @(Get-Command python.exe -All -CommandType Application -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    $found | Where-Object { $_ -and ($_ -notmatch '\\WindowsApps\\') -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique
}

function Test-Python([string]$Exe) {
    # 가상환경이 아닌 64비트 Python 3.14이고 필요한 기능이 있으면 버전을 돌려준다. 아니면 아무것도 돌려주지 않는다.
    $code = 'import sys,tkinter,venv,ensurepip;v=sys.version_info;ok=v[:2]==(3,14) and sys.maxsize>2**32 and sys.prefix==sys.base_prefix;print(v[0],v[1],v[2]) if ok else sys.exit(3)'
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $out = & $Exe -I -X utf8 -c $code 2>$null
        if ($LASTEXITCODE -eq 0 -and "$out" -match '^3 14 \d+$') { return ("$out" -replace ' ', '.') }
    } catch { } finally { $ErrorActionPreference = $old }
}

function Find-Python([string]$Wanted) {
    # 확인한 버전과 같은 Python을 먼저 쓰고, 없으면 다른 3.14 버전을 쓴다.
    $usable = @()
    foreach ($exe in @(Get-PythonCandidates)) {
        $version = Test-Python $exe
        if ($version -eq $Wanted) { return $exe }
        if ($version) { $usable += $exe }
    }
    if ($usable.Count) { return $usable[0] }
}

# %% 2. 동의를 받아 Python 설치
function Get-SavedEnvironment {
    # 저장된 사용자·시스템 환경변수 (설치 전후 비교용, 읽기만 함)
    $rows = foreach ($scope in 'User', 'Machine') {
        $values = [Environment]::GetEnvironmentVariables($scope)
        foreach ($name in ($values.Keys | Sort-Object)) { "$scope|$name=$($values[$name])" }
    }
    $rows -join "`n"
}

function Get-PythonFile($Info, [string]$Target) {
    # 공식 주소에서 받고 크기를 확인한 뒤에만 정해진 이름으로 바꾼다.
    $partial = "$Target.partial"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Target) | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Info.url -OutFile $partial -UseBasicParsing
    if ((Get-Item -LiteralPath $partial).Length -ne $Info.download_bytes) {
        Remove-Item -LiteralPath $partial -Force
        throw '받은 Python 파일의 크기가 공식 파일과 달라 실행하지 않고 지웠어요.'
    }
    Move-Item -LiteralPath $partial -Destination $Target -Force
}

function Test-PythonSignature($Info, [string]$File) {
    $sign = Get-AuthenticodeSignature -LiteralPath $File
    "$($sign.Status)" -eq 'Valid' -and $sign.SignerCertificate -and
        $sign.SignerCertificate.Subject -match ('(^|, )CN="?' + [regex]::Escape($Info.signer) + '"?(,|$)')
}

function Get-PythonArguments {
    # 실행기(launcher)는 기본값이 모든 사용자용이라 관리자 권한이 필요할 수 있으므로 설치하지 않는다.
    @('/passive', 'InstallAllUsers=0', 'PrependPath=0', 'AppendPath=0', 'AssociateFiles=0', 'Shortcuts=0', 'Include_launcher=0',
      'InstallLauncherAllUsers=0', 'Include_pip=1', 'Include_tcltk=1', 'Include_test=0', 'Include_doc=0')
}

function Install-Python($Info) {
    # 동의하지 않거나 확인에 실패하면 설치 프로그램을 실행하지 않는다. 설치했으면 $true
    $mb = [math]::Round($Info.download_bytes / 1MB)
    Write-Host ''
    Write-Host '[동의 필요] Python 추가 설치'
    Write-Host '  이유: SafeMate를 실행할 64비트 Python 3.14를 찾지 못했어요.'
    Write-Host "  버전: $($Info.version) (64비트)"
    Write-Host "  출처: $($Info.url)"
    Write-Host "  크기: ${mb}MB를 받고, 설치 후 약 $([math]::Round($Info.installed_bytes / 1MB))MB(예상)"
    Write-Host "  확인 방법: 공식 파일 크기와 $($Info.signer)의 디지털 서명"
    Write-Host '  바뀌는 것: 현재 사용자용 Python 3.14만 추가(기존 Python, PATH, 파일 연결, 시작 메뉴는 바꾸지 않음, 관리자 권한 없음)'
    if (@($Info.verified_on).Count -eq 0) { Write-Host '  확인 상태: 이 설치 방법은 아직 실제로 확인되지 않은 후보예요.' }
    $answer = Read-Host '설치하려면 Y를 입력하고 Enter를 누르세요. 다른 값을 입력하면 설치하지 않아요'
    if ("$answer".Trim() -notin 'Y', 'y') {
        Write-Host 'Python을 설치하지 않았어요. 직접 설치하려면 https://www.python.org/downloads/windows/ 에서 64비트 Python 3.14를 설치해 주세요.'
        return $false
    }
    $file = Join-Path $SafeMateRoot ".safemate\runtime\downloads\python-$($Info.version)-amd64.exe"
    $before = Get-SavedEnvironment
    if (-not (Test-Path -LiteralPath $file) -or (Get-Item -LiteralPath $file).Length -ne $Info.download_bytes) {
        Write-Host '공식 사이트에서 Python을 받고 있어요.'
        Get-PythonFile $Info $file
    }
    if (-not (Test-PythonSignature $Info $file)) {
        Remove-Item -LiteralPath $file -Force
        throw '받은 Python 파일의 디지털 서명이 올바르지 않아 실행하지 않고 지웠어요.'
    }
    Write-Host '서명을 확인했어요. Python을 설치하고 있어요.'
    $process = Start-Process -FilePath $file -ArgumentList (Get-PythonArguments) -Wait -PassThru
    if ((Get-SavedEnvironment) -ne $before) { Write-Host '주의: Python을 설치하는 동안 저장된 환경변수가 바뀌었어요. 진행을 돕는 분께 알려 주세요.' }
    if ($process.ExitCode -ne 0) { throw "Python 설치가 끝나지 않았어요. (종료 코드 $($process.ExitCode))" }
    return $true
}

# %% 3. 시작
function Invoke-SafeMateInstall {
    $info = ([IO.File]::ReadAllText((Join-Path $SafeMateRoot 'install_manifest.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json).python
    $python = Find-Python $info.version
    if ($FindOnly) {
        Write-Host $(if ($python) { "PYTHON_FOUND $(Test-Python $python)" } else { 'PYTHON_MISSING' })
        return $(if ($python) { 0 } else { 1 })
    }
    if (-not $python) {
        if ($Check) { Write-Host 'Python 3.14(64비트): 없음'; return 1 }
        if (-not (Install-Python $info)) { return 1 }
        $python = Find-Python $info.version
        if (-not $python) { throw 'Python을 설치했지만 찾지 못했어요. 컴퓨터를 다시 시작한 뒤 설치 파일을 다시 실행해 주세요.' }
    }
    $options = @('-X', 'utf8', (Join-Path $SafeMateRoot 'safemate_install.py'))
    if ($Check) { $options += '--check' }
    $process = Start-Process -FilePath $python -ArgumentList ($options | ForEach-Object { '"' + $_ + '"' }) -NoNewWindow -Wait -PassThru
    return $process.ExitCode
}

if (-not $LoadOnly) {
    try {
        $result = @(Invoke-SafeMateInstall)
        exit $result[-1]
    } catch {
        Write-Host ''
        Write-Host "설치를 계속할 수 없어요. $($_.Exception.Message)"
        Write-Host '인터넷 연결을 확인한 뒤 install_safemate.cmd를 다시 실행해 주세요.'
        exit 1
    }
}
