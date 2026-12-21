<#
.SYNOPSIS
  Capability baseline for Qwen2.5-0.5B-Instruct (CPU, fp32, 6 threads) with lm-eval.

.DESCRIPTION
  Prints a runtime estimate, checks that git is clean, then runs one task at a time.
  Output: results/baseline/<task>/ (lm-eval JSON plus run_info_<timestamp>.json).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_baseline.ps1 -EstimateOnly
  powershell -ExecutionPolicy Bypass -File scripts\run_baseline.ps1 -Tasks arc_challenge,hellaswag
#>
param(
    [string[]]$Tasks = @("arc_challenge", "hellaswag", "mmlu", "gsm8k", "ifeval"),
    [switch]$EstimateOnly
)
$ErrorActionPreference = "Stop"

$Model    = "Qwen/Qwen2.5-0.5B-Instruct"
$Revision = "7ae557604adf67be50417f59c2c2f167def9a775"  # pinned so the weights cannot change
$Threads  = 6
$Limit    = 200   # first 200 questions per task; for mmlu, per subject
$Seed     = 0

$MmluSubjects = @(
    "mmlu_high_school_mathematics",     # maths
    "mmlu_high_school_biology",         # science
    "mmlu_philosophy",                  # humanities
    "mmlu_high_school_macroeconomics",  # social science
    "mmlu_clinical_knowledge"           # medicine
) -join ","

# Chat: apply Qwen's chat template. Keep these settings fixed for every model compared.
# Low/High: rough minutes for 200 questions, excluding startup. Based on this laptop's
# fp32 speeds (~490 prompt tokens/s, ~16.5 decode tokens/s, ~6 short scoring requests/s)
# and GUESSED prompt/answer lengths. ifeval's high end assumes every answer hits the
# 1280-token cap. gsm8k is based on a measured 48 min run at the 256-token default.
# GenKwargs: gsm8k needs 512 tokens; at the default 256, 48 of 200 answers were cut off.
$Config = [ordered]@{
    arc_challenge = @{ LmTasks = "arc_challenge"; Shots = 0; Chat = $false; Low = 2;  High = 4 }
    hellaswag     = @{ LmTasks = "hellaswag";     Shots = 0; Chat = $false; Low = 2;  High = 5 }
    mmlu          = @{ LmTasks = $MmluSubjects;   Shots = 5; Chat = $false; Low = 10; High = 32 }
    gsm8k         = @{ LmTasks = "gsm8k";         Shots = 5; Chat = $true;  Low = 45; High = 62; GenKwargs = "max_gen_toks=512" }
    ifeval        = @{ LmTasks = "ifeval";        Shots = 0; Chat = $true;  Low = 40; High = 260 }
}
$StartupLow = 1; $StartupHigh = 4   # minutes per task for imports, model load, dataset download

$Root  = Split-Path -Parent $PSScriptRoot
$LmEval = Join-Path $Root ".venv\Scripts\lm-eval.exe"

# With -File, "a,b" arrives as one string.
$Tasks = @($Tasks | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($t in $Tasks) {
    if (-not $Config.Contains($t)) { throw "Unknown task '$t'. Choose from: $($Config.Keys -join ', ')" }
}

# --- 1. Estimate ---
Write-Host "Estimated runtime (rough guess, not a measurement):"
$low = 0; $high = 0
foreach ($t in $Tasks) {
    $l = $Config[$t].Low + $StartupLow; $h = $Config[$t].High + $StartupHigh
    $low += $l; $high += $h
    Write-Host ("  {0,-14} {1,4} - {2,4} min" -f $t, $l, $h)
}
Write-Host ("  {0,-14} {1,4} - {2,4} min ({3:N1} - {4:N1} h)" -f "TOTAL", $low, $high, ($low / 60), ($high / 60))
if ($EstimateOnly) { exit 0 }

# --- 2. Git must be clean, so each result maps to a commit ---
$dirty = git -C $Root status --porcelain
if ($LASTEXITCODE -ne 0) { throw "git status failed" }
if ($dirty) {
    Write-Host "`nGit is not clean. Commit these first, then rerun:" -ForegroundColor Yellow
    $dirty | ForEach-Object { Write-Host "  $_" }
    exit 1
}
$commit = git -C $Root rev-parse HEAD

# --- 3. Run tasks one at a time ---
$env:HF_HOME = "E:\hf_cache"
$env:HF_HUB_DISABLE_XET = "1"     # the Xet downloader ran out of memory on this laptop
$env:OMP_NUM_THREADS = "$Threads"
$env:PYTHONUTF8 = "1"             # lm-eval prints arrows that break the default code page

Push-Location $Root
try {
    foreach ($t in $Tasks) {
        $c = $Config[$t]
        $outDir = Join-Path $Root "results\baseline\$t"
        New-Item -ItemType Directory -Force $outDir | Out-Null

        $lmArgs = @(
            "run", "--model", "hf",
            "--model_args", "pretrained=$Model,revision=$Revision,dtype=float32",
            "--tasks", $c.LmTasks,
            "--num_fewshot", $c.Shots,
            "--limit", $Limit,
            "--batch_size", "1",
            "--device", "cpu",
            "--seed", $Seed,
            "--output_path", $outDir,
            "--log_samples"   # keep every prompt and answer for per-question comparison
        )
        if ($c.Chat) { $lmArgs += "--apply_chat_template" }
        if ($c.GenKwargs) { $lmArgs += @("--gen_kwargs", $c.GenKwargs) }

        $start = Get-Date
        Write-Host "`n=== $t (started $($start.ToString('HH:mm:ss'))) ===" -ForegroundColor Cyan
        & $LmEval @lmArgs
        $code = $LASTEXITCODE
        $minutes = [math]::Round(((Get-Date) - $start).TotalMinutes, 2)
        if ($code -ne 0) { throw "$t failed with exit code $code after $minutes min" }

        # Details lm-eval does not log itself.
        $info = [ordered]@{
            task = $t; git_commit = $commit; threads = $Threads; seed = $Seed
            started = $start.ToString("s"); wall_minutes = $minutes
            lm_eval_args = @($lmArgs | ForEach-Object { "$_".Replace("$Root\", "") })
        } | ConvertTo-Json
        $infoPath = Join-Path $outDir ("run_info_{0}.json" -f $start.ToString("yyyyMMdd_HHmmss"))
        [IO.File]::WriteAllText($infoPath, $info)   # UTF-8 without BOM
        Write-Host "=== $t finished in $minutes min ===" -ForegroundColor Green
    }
}
finally { Pop-Location }
