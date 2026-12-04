# Checks on the folder CellQuant is installed from, and clean build copies of it.
# Loaded by install_windows.ps1.
#
# Why: pip builds CellQuant inside the project folder (build\ and *.egg-info).
# In a folder that OneDrive (or similar) syncs, or that the user cannot write to
# (for example C:\Program Files), the build fails with errors such as
# "[WinError 183] Cannot create a file when that file already exists" or
# "Access is denied", and the install log cannot be written either.

function Test-CellQuantFolderWritable {
    param([Parameter(Mandatory)][string]$Path)

    $Probe = Join-Path $Path (".cellquant_write_test_" + [guid]::NewGuid().ToString('N'))
    try {
        Set-Content -LiteralPath $Probe -Value 'x' -ErrorAction Stop
        Remove-Item -LiteralPath $Probe -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

function Get-CellQuantFallbackLogPath {
    $Base = $env:LOCALAPPDATA
    if (-not $Base) { $Base = $env:TEMP }
    $Folder = Join-Path $Base 'CellQuant'
    if (-not (Test-Path -LiteralPath $Folder)) {
        New-Item -ItemType Directory -Path $Folder -Force | Out-Null
    }
    return (Join-Path $Folder 'install_last.log')
}

# Returns a log path whose folder can be written: the wanted one, else
# %LOCALAPPDATA%\CellQuant\install_last.log.
function Resolve-CellQuantLogPath {
    param([Parameter(Mandatory)][string]$Wanted)

    $Folder = Split-Path -Parent $Wanted
    if ($Folder -and (Test-Path -LiteralPath $Folder -PathType Container) -and (Test-CellQuantFolderWritable -Path $Folder)) {
        return $Wanted
    }
    return (Get-CellQuantFallbackLogPath)
}

# Names the sync service when the folder is inside OneDrive, Dropbox and so on.
# Returns $null when it is not.
function Get-CellQuantSyncedFolderName {
    param([Parameter(Mandatory)][string]$Path)

    $Full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\') + '\'
    foreach ($Name in @('OneDrive', 'OneDriveConsumer', 'OneDriveCommercial')) {
        $Root = [Environment]::GetEnvironmentVariable($Name)
        if ($Root) {
            $Root = $Root.TrimEnd('\') + '\'
            if ($Full.StartsWith($Root, [System.StringComparison]::OrdinalIgnoreCase)) { return 'OneDrive' }
        }
    }
    if ($Full -match '(?i)\\OneDrive([ -][^\\]*)?\\') { return 'OneDrive' }
    if ($Full -match '(?i)\\Dropbox( [^\\]*)?\\') { return 'Dropbox' }
    if ($Full -match '(?i)\\(Google ?Drive|My Drive)\\') { return 'Google Drive' }
    if ($Full -match '(?i)\\iCloud ?Drive\\') { return 'iCloud Drive' }
    if ($Full -match '(?i)\\Box( Sync)?\\') { return 'Box' }
    return $null
}

# Returns a plain-language problem when CellQuant should not be installed from
# this folder, or $null. The message ends with the suggested folder.
function Get-CellQuantSourceFolderProblem {
    param(
        [Parameter(Mandatory)][string]$Path,
        [string]$Suggested = 'C:\CellQuant-main'
    )

    $Lines = @()
    $Synced = Get-CellQuantSyncedFolderName -Path $Path
    if ($Synced) {
        $Lines += "This folder is inside $Synced. $Synced syncs and can lock files while CellQuant is installed,"
        $Lines += 'which makes the install fail (for example: "[WinError 183] Cannot create a file when that file already exists").'
    }
    $Full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\') + '\'
    $Protected = $false
    foreach ($Name in @('ProgramFiles', 'ProgramFiles(x86)', 'windir')) {
        $Root = [Environment]::GetEnvironmentVariable($Name)
        if ($Root -and $Full.StartsWith($Root.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) { $Protected = $true }
    }
    if ($Protected -or -not (Test-CellQuantFolderWritable -Path $Path)) {
        $Lines += 'This folder is not writable for your Windows account (for example C:\Program Files), so the install'
        $Lines += 'fails with "Access is denied".'
    }
    if ($Lines.Count -eq 0) {
        return $null
    }
    $Lines += ''
    $Lines += "Suggested: copy the CellQuant-main folder to $Suggested (any folder outside OneDrive and Program Files),"
    $Lines += 'then double-click Install CellQuant.bat there.'
    return ($Lines -join [Environment]::NewLine)
}

# Deletes build\ and *.egg-info left in the project folder by an earlier,
# failed or interrupted install. Best effort: returns $true when none is left.
function Clear-CellQuantBuildLeftovers {
    param([Parameter(Mandatory)][string]$Root)

    $Targets = @()
    foreach ($Name in @('build', 'dist')) {
        $Item = Join-Path $Root $Name
        if (Test-Path -LiteralPath $Item) { $Targets += $Item }
    }
    $Targets += @(Get-ChildItem -LiteralPath $Root -Filter '*.egg-info' -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    $Left = $true
    foreach ($Item in $Targets) {
        try {
            Remove-Item -LiteralPath $Item -Recurse -Force -ErrorAction Stop
        } catch {
            Write-Host "  Could not delete the old build folder $Item ($($_.Exception.Message))" -ForegroundColor Yellow
            $Left = $false
        }
    }
    return $Left
}

# Copies the project (without .git, build folders and caches) to a new folder in
# %TEMP% and returns its path. pip then builds there, not in the project folder.
function New-CellQuantBuildCopy {
    param([Parameter(Mandatory)][string]$Root)

    $Base = $env:TEMP
    if (-not $Base) { $Base = [System.IO.Path]::GetTempPath() }
    $Target = Join-Path $Base ('cellquant-build-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
    $PreviousEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & robocopy.exe $Root $Target /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 /XD .git build dist __pycache__ .venv venv '*.egg-info' /XF '*.pyc' '*.nd2' '*.log' | Out-Null
        $Code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PreviousEap
    }
    # robocopy uses 0 to 7 for success.
    if ($Code -ge 8) {
        Remove-Item -LiteralPath $Target -Recurse -Force -ErrorAction SilentlyContinue
        throw "Could not copy CellQuant to a temporary build folder (robocopy exit code $Code)."
    }
    return $Target
}
