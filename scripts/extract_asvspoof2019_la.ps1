param(
    [Parameter(Mandatory = $true)]
    [string]$ArchivePath,
    [Parameter(Mandatory = $true)]
    [string]$DestinationRoot
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$original = Join-Path $DestinationRoot 'original'
$metadata = Join-Path $DestinationRoot 'metadata'
New-Item -ItemType Directory -Force -Path $original, $metadata | Out-Null

$archiveCopy = Join-Path $original 'LA.zip'
if (-not (Test-Path -LiteralPath $archiveCopy)) {
    Copy-Item -LiteralPath $ArchivePath -Destination $archiveCopy
}

$zip = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
try {
    foreach ($entry in $zip.Entries) {
        $name = $entry.FullName
        $wanted = $name -match '^LA/ASVspoof2019_LA_(train|dev)/' -or
            $name -match '^LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019\.LA\.cm\.(train\.trn|dev\.trl)\.txt$' -or
            $name -match '^LA/ASVspoof2019_LA_asv_protocols/ASVspoof2019\.LA\.asv\.dev\.'
        if (-not $wanted -or [string]::IsNullOrWhiteSpace($entry.Name)) { continue }

        if ($name -match '/ASVspoof2019_LA_(cm|asv)_protocols/') {
            $destination = Join-Path $metadata $entry.Name
        } else {
            $destination = Join-Path $original $name.Substring(3)
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
        if (-not (Test-Path -LiteralPath $destination)) {
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destination)
        }
    }
} finally {
    $zip.Dispose()
}
