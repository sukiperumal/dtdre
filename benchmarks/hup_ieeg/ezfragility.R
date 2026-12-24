# Mean normalised fragility per contact with EZFragility's own functions (stable-lambda search included).
# Usage: Rscript ezfragility.R EZFRAGILITY_CLONE FILE.bin...   Writes FILE.frag
a <- commandArgs(TRUE)
for (f in c("utils.r", "rigde.r", "fragStat.r")) source(file.path(a[1], "R", f))
m <- parse(file.path(a[1], "R", "main.r"))
for (e in m) if (is.call(e) && identical(as.character(e[[2]])[1], "standardizeIEEG")) eval(e)
for (p in a[-1]) {
  if (file.exists(sub("bin$", "frag", p))) next
  h <- file(p, "rb"); d <- readBin(h, "double", 3); x <- matrix(readBin(h, "double", d[1] * d[2]), d[1]); close(h)
  x <- standardizeIEEG(x); w <- floor(.25 * d[3]); st <- floor(.5 * d[3])
  s <- seq(0, ncol(x) - w, by = st)
  F <- sapply(s, function(o) { i <- o + seq_len(w - 1); fragilityRow(ridgeSearch(x[, i], x[, i + 1]), 100) })
  writeLines(format(rowMeans(F), digits = 10), sub("bin$", "frag", p)); cat(p, dim(x), ncol(F), "\n")
}
