param([string]$Label, [int]$Cold = 5, [int]$Warm = 20)
[Threading.Thread]::CurrentThread.CurrentCulture = "en-US"
$F = "solar-api"; $R = "eu-central-1"
$URL = aws lambda get-function-url-config --function-name $F --region $R --query FunctionUrl --output text

function Get-Seconds {
    $r = curl.exe -s -o NUL -w "%{http_code} %{time_total}" --max-time 90 -X POST "${URL}predict" -H "Content-Type: application/json" --data-binary "@aws/predict-body.json"
    $code, $time = $r.Trim().Split(" ")
    if ($code -ne "200") { throw "HTTP $code. Stop and send this message." }
    [double]$time
}

$coldTimes = foreach ($i in 1..$Cold) {
    aws lambda update-function-configuration --function-name $F --region $R --environment "Variables={COLD_TEST=$Label-$i}" --query LastUpdateStatus --output text | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "AWS did not accept the change. Stop and send this message." }
    aws lambda wait function-updated-v2 --function-name $F --region $R
    $t = Get-Seconds
    Write-Host ("cold {0}: {1:N2} s" -f $i, $t)
    $t
}
$warmTimes = foreach ($i in 1..$Warm) { Get-Seconds }

$c = @($coldTimes | Sort-Object); $w = @($warmTimes | Sort-Object)
$line = "{0}: cold median {1:N2} s (min {2:N2}, max {3:N2}, n={4}); warm median {5:N0} ms (min {6:N0}, max {7:N0}, n={8})" -f $Label, $c[[int][math]::Floor($Cold / 2)], $c[0], $c[-1], $Cold, (1000 * $w[[int][math]::Floor($Warm / 2)]), (1000 * $w[0]), (1000 * $w[-1]), $Warm
$line
Add-Content -Encoding ascii aws\latency.txt $line
