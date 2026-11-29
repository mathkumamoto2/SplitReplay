[CmdletBinding()]
param([switch]$Public)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$repo = 'mathkumamoto2/SplitReplay'
$repoUrl = 'https://github.com/' + $repo + '.git'
foreach ($tool in @('gh','git')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Install $tool first. GitHub CLI: https://cli.github.com/" }
}
& gh auth status
if ($LASTEXITCODE -ne 0) { throw 'Run gh auth login first.' }
$login = & gh api user --jq '.login'
if ($LASTEXITCODE -ne 0 -or $login -ne 'mathkumamoto2') { throw 'Sign in to mathkumamoto2 before publishing.' }
if (-not (Test-Path '.git')) {
    & git init -b main
    if ($LASTEXITCODE -ne 0) { throw 'git init failed.' }
}
# This script never force-pushes, changes an existing repo visibility, or
# imports into an unrelated repository. It is intended for this fresh archive.
$branch = & git branch --show-current
if ($LASTEXITCODE -ne 0 -or $branch -ne 'main') { throw 'Expected a new main branch.' }
$existingOrigin = & git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0 -and $existingOrigin -notin @($repoUrl, "https://github.com/$repo", "git@github.com:$repo.git")) { throw "Unexpected origin: $existingOrigin" }
& gh repo view $repo --json nameWithOwner 2>$null | Out-Null
$exists = $LASTEXITCODE -eq 0
if ($exists -and -not $existingOrigin) { throw "Repository already exists but origin is not configured. Inspect it before pushing; no changes made." }
& git add -- .
if ($LASTEXITCODE -ne 0) { throw 'git add failed.' }
& git diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    & git commit -m 'feat: implement SplitReplay audit workspace MVP'
    if ($LASTEXITCODE -ne 0) { throw 'Commit failed; configure Git user.name and user.email if required.' }
} elseif ($LASTEXITCODE -ne 0) { throw 'git diff failed.' }
if (-not $exists) {
    if ($Public) { $visibility = '--public' } else { $visibility = '--private' }
    & gh repo create $repo $visibility --source=. --remote=origin --push --description 'Evidence-first machine learning evaluation and data leakage audit workspace.'
    if ($LASTEXITCODE -ne 0) { throw 'Repository creation/push failed. Check GitHub access and inspect origin before retrying.' }
} else {
    & git push -u origin main
    if ($LASTEXITCODE -ne 0) { throw 'Push failed. Existing repository history was not overwritten.' }
}
$existingJson = & gh issue list --repo $repo --state all --limit 100 --json title
if ($LASTEXITCODE -ne 0) { throw 'Could not read existing issues.' }
$existingTitles = @(($existingJson -join "`n" | ConvertFrom-Json) | ForEach-Object {$_.title})
$issues = Get-Content 'docs/issues.json' -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($issue in $issues) {
    if ($existingTitles -contains $issue.title) { Write-Host "Skip existing: $($issue.title)"; continue }
    & gh issue create --repo $repo --title $issue.title --body $issue.body
    if ($LASTEXITCODE -ne 0) { throw "Issue creation failed: $($issue.title). Re-run to continue without duplicates." }
}
Write-Host "Repository: https://github.com/$repo"
Write-Host "Issues: https://github.com/$repo/issues"
