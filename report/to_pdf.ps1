param($src, $dst)
$w = New-Object -ComObject Word.Application; $w.Visible = $false
$doc = $w.Documents.Open($src); $doc.Repaginate(); $n = $doc.ComputeStatistics(2)
$doc.ExportAsFixedFormat($dst, 17); $doc.Close(0); $w.Quit(); "pages: $n"
