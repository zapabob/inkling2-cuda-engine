$ErrorActionPreference = 'Stop'
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64 -no_logo' | Out-Null
$env:PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;' + $env:PATH
$root = 'H:\Strata\inkling2-cuda-engine'
$src = "$root\src\cuda_kernels.cu"
$backup = "$root\cuda_kernels.baseline.cu"
$build = 'H:\Strata\build\inkling2-cuda-engine'
$engine = "$build\inkling2-engine.exe"
$tests = "$build\inkling2-tests.exe"
$results = @()
$genomes = @(@(8,16,16), @(0,0,0), @(16,16,16), @(0,16,16), @(16,0,16), @(16,16,0), @(24,16,16), @(8,8,8))
foreach ($g in $genomes) {
    $tag = $g -join '-'
    Write-Output ("START $tag")
    Copy-Item -LiteralPath $backup -Destination $src -Force
    $text = [IO.File]::ReadAllText($src)
    $text = $text.Replace('constexpr int kStride = kBK + 8;', "constexpr int kStride = kBK + $($g[0]);")
    $text = $text.Replace('constexpr int kStride = kBK + 16;', "constexpr int kStride = kBK + $($g[1]);")
    $text = $text.Replace('constexpr int kDataStride = kBKBytes + 16;', "constexpr int kDataStride = kBKBytes + $($g[2]);")
    [IO.File]::WriteAllText($src, $text)
    cmake --build $build --parallel 4 *> "$root\stride-$tag-build.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='build'}; continue }
    & $tests *> "$root\stride-$tag-tests.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='tests'}; continue }
    & $engine bench-tc *> "$root\stride-$tag-bench.log"
    $line = (Get-Content "$root\stride-$tag-bench.log" | Select-String 'BF16=').Line
    if (-not ($line -match 'BF16=([0-9.]+).*INT8=([0-9.]+).*NVFP4=([0-9.]+)')) { $results += @{genome=$tag; ok=$false; error='bench'}; continue }
    $row = @{genome=$tag; ok=$true; bf16=[double]$Matches[1]; int8=[double]$Matches[2]; nvfp4=[double]$Matches[3]}
    $results += $row
    Write-Output ("RESULT $tag bf16=" + $row.bf16 + " int8=" + $row.int8 + " nvfp4=" + $row.nvfp4)
    ($results | ConvertTo-Json -Depth 3) | Set-Content "$root\stride-results.json" -Encoding UTF8
}
$ok = @($results | Where-Object { $_.ok })
if ($ok.Count -gt 0) {
    $best = $ok | Sort-Object -Property @{Expression={$_.bf16 + $_.int8 + $_.nvfp4}} -Descending | Select-Object -First 1
    Write-Output ("BEST " + $best.genome + " score=" + ($best.bf16 + $best.int8 + $best.nvfp4))
    ($best | ConvertTo-Json -Depth 3) | Set-Content "$root\stride-best.json" -Encoding UTF8
}
Copy-Item -LiteralPath $backup -Destination $src -Force
