param(
  [string]$JumpUser = "kongwt5",
  [string]$ClusterUser = "kongwt5",
  [string]$JumpHost = "172.16.108.134",
  [string]$ClusterHost = "192.168.10.15",
  [string]$RemoteDir = "~/projects/OpenSearch-VL-main",
  [switch]$RunRemoteDownload
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ArchivePath = Join-Path $env:TEMP "OpenSearch-VL-main-sync.tar.gz"
$RemoteArchive = "~/tmp/OpenSearch-VL-main-sync.tar.gz"

Write-Host "Repo root: $RepoRoot"
Write-Host "Remote:    $ClusterUser@${ClusterHost}:$RemoteDir via $JumpUser@$JumpHost"
Write-Host "Archive:   $ArchivePath"

if (Test-Path $ArchivePath) {
  Remove-Item -LiteralPath $ArchivePath -Force
}

$excludeArgs = @(
  "--exclude=.git",
  "--exclude=./SFT/data/new_fvqa",
  "--exclude=./SFT/data/new_livevqa",
  "--exclude=./SFT/data/palace",
  "--exclude=./SFT/data/WebQA",
  "--exclude=./SFT/data/wikiart",
  "--exclude=./SFT/data/wiki_en",
  "--exclude=./SFT/data/wiki_zh",
  "--exclude=./SFT/data/*.zip",
  "--exclude=./SFT/data/*.parts",
  "--exclude=./**/__pycache__",
  "--exclude=./.pytest_cache"
)

Write-Host "Creating archive without local SFT dataset payloads..."
& tar.exe -czf $ArchivePath @excludeArgs -C $RepoRoot .
if ($LASTEXITCODE -ne 0) {
  throw "tar failed with exit code $LASTEXITCODE"
}

$archiveSizeGb = [math]::Round((Get-Item $ArchivePath).Length / 1GB, 3)
Write-Host "Archive ready: $archiveSizeGb GB"

$sshBase = @(
  "-o", "StrictHostKeyChecking=accept-new",
  "-J", "$JumpUser@$JumpHost",
  "$ClusterUser@$ClusterHost"
)

Write-Host "Preparing remote directories..."
& ssh.exe @sshBase "mkdir -p ~/projects ~/tmp"
if ($LASTEXITCODE -ne 0) {
  throw "remote mkdir failed with exit code $LASTEXITCODE"
}

Write-Host "Uploading archive..."
$scpTarget = "${ClusterUser}@${ClusterHost}:$RemoteArchive"
& scp.exe -o "StrictHostKeyChecking=accept-new" -o "ProxyJump=$JumpUser@$JumpHost" $ArchivePath $scpTarget
if ($LASTEXITCODE -ne 0) {
  throw "scp upload failed with exit code $LASTEXITCODE"
}

Write-Host "Extracting on remote..."
$remoteCmd = "rm -rf $RemoteDir && mkdir -p $RemoteDir && tar -xzf $RemoteArchive -C $RemoteDir && rm -f $RemoteArchive"
& ssh.exe @sshBase $remoteCmd
if ($LASTEXITCODE -ne 0) {
  throw "remote extract failed with exit code $LASTEXITCODE"
}

Write-Host "Sync complete: $RemoteDir"

if ($RunRemoteDownload) {
  Write-Host "Starting remote SearchVL-SFT-36K download..."
  & ssh.exe @sshBase "cd $RemoteDir && bash scripts/cluster_download_sft36k.sh"
  if ($LASTEXITCODE -ne 0) {
    throw "remote SFT download failed with exit code $LASTEXITCODE"
  }
} else {
  Write-Host "To download SFT data on the cluster, run:"
  Write-Host "ssh -J $JumpUser@$JumpHost $ClusterUser@$ClusterHost 'cd $RemoteDir && bash scripts/cluster_download_sft36k.sh'"
}
