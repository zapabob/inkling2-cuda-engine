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

$genomes = @(
    @(64,64,64), @(128,128,128), @(32,32,32),
    @(128,64,64), @(64,128,64), @(64,64,128),
    @(128,128,64), @(64,128,128), @(128,64,128)
)
foreach ($g in $genomes) {
    $tag = $g -join '-'
    Write-Output ("START $tag")
    Copy-Item -LiteralPath $backup -Destination $src -Force
    $text = Get-Content -LiteralPath $src -Raw
    $lines = $text -split "`n"
    $idx = 0
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match 'constexpr int kBN = 64;') {
            $lines[$i] = $lines[$i] -replace '64', [string]$g[$idx]
            $idx++
        }
    }
    if ($idx -ne 3) { throw "Expected 3 kBN constants, found $idx" }
    [IO.File]::WriteAllText($src, ($lines -join "`n"))
    cmake --build $build --parallel 4 *> "$root\tune-$tag-build.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='build failed'}; continue }
    & $tests *> "$root\tune-$tag-tests.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='tests failed'}; continue }
    & $engine bench-tc *> "$root\tune-$tag-bench.log"
    if ($LASTEXITCODE -ne 0) { $results += @{genome=$tag; ok=$false; error='bench failed'}; continue }
    $line = (Get-Content "$root\tune-$tag-bench.log" | Select-String 'BF16=').Line
    if (-not ($line -match 'BF16=([0-9.]+).*INT8=([0-9.]+).*NVFP4=([0-9.]+)')) { throw "unparsable bench: $line" }
    $row = @{genome=$tag; ok=$true; bf16=[double]$Matches[1]; int8=[double]$Matches[2]; nvfp4=[double]$Matches[3]}
    $results += $row
    Write-Output ("RESULT $tag bf16=" + $row.bf16 + " int8=" + $row.int8 + " nvfp4=" + $row.nvfp4)
    ($results | ConvertTo-Json -Depth 3) | Set-Content "$root\tune-results.json" -Encoding UTF8
}
$ok = @($results | Where-Object { $_.ok })
if ($ok.Count -gt 0) {
    $best = $ok | Sort-Object -Property @{Expression={$_.bf16 + $_.int8 + $_.nvfp4}} -Descending | Select-Object -First 1
    Write-Output ("BEST " + $best.genome + " score=" + ($best.bf16 + $best.int8 + $best.nvfp4))
    ($best | ConvertTo-Json -Depth 3) | Set-Content "$root\tune-best.json" -Encoding UTF8
}
