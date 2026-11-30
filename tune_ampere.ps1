$ErrorActionPreference = 'Stop'
$root = 'H:\Strata\inkling2-cuda-engine'
$src = "$root\src\ampere_gemm.cu"
$backup = "$root\ampere_gemm.baseline.cu"
$benchExe = 'H:\Strata\build\ampere_gemm_bench.exe'
$testsExe = 'H:\Strata\build\inkling2-cuda-engine\inkling2-tests.exe'
$results = @()
$genomes = @(@(4,3,8), @(8,3,8), @(16,3,8), @(2,3,8), @(4,2,8), @(4,4,8), @(4,3,0), @(4,3,16))
foreach ($g in $genomes) {
    $tag = $g -join '-'
    Copy-Item -LiteralPath $backup -Destination $src -Force
    $t = [IO.File]::ReadAllText($src)
    $t = $t.Replace('constexpr int kNumStages = 3;', "constexpr int kNumStages = $($g[1]);")
    $t = $t.Replace('constexpr int kSmemPad = 8;', "constexpr int kSmemPad = $($g[2]);")
    $t = $t.Replace('constexpr int kPromoteIntervalTiles = 4;', "constexpr int kPromoteIntervalTiles = $($g[0]);")
    [IO.File]::WriteAllText($src, $t)
    & "$root\build-gemm-bench.cmd" *> "$root\amp-$tag-build.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='build'}; continue }
    & $testsExe --ampere-gemm *> "$root\amp-$tag-test.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='ampere-gemm test'}; continue }
    $out = & $benchExe
    if (-not ($out -match 'gflops=([0-9.]+).*max_abs_err=([0-9.]+)')) { $results += @{genome=$tag; ok=$false; error='bench'}; continue }
    $row = @{genome=$tag; ok=$true; gflops=[double]$Matches[1]; err=[double]$Matches[2]}
    $results += $row
    Write-Output ("RESULT $tag gflops=" + [math]::Round($row.gflops,1) + " err=" + $row.err)
    ($results | ConvertTo-Json -Depth 3) | Set-Content "$root\ampere-results.json" -Encoding UTF8
}
$best = @($results | Where-Object { $_.ok }) | Sort-Object -Property gflops -Descending | Select-Object -First 1
if ($best) { Write-Output ("BEST " + $best.genome + " gflops=" + [math]::Round($best.gflops,1)) }
Copy-Item -LiteralPath $backup -Destination $src -Force
