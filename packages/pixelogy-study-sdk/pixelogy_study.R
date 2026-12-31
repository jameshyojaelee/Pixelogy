# R SDK for reading and verifying `.pixelogy-study` workspaces (`pixelogy-study-v1`).
#
# Uses base R with optional `jsonlite`, `tiff`, `openssl`, and `digest` support.

STUDY_SCHEMA_VERSION <- "pixelogy-study-v1"

.pixelogy_is_symlink <- function(path) {
  target <- Sys.readlink(path)
  !is.na(target) && nzchar(target)
}

.pixelogy_sanitize_component <- function(name) {
  if (!is.character(name) || length(name) != 1L || !nzchar(name)) {
    stop("study path component must be a non-empty string", call. = FALSE)
  }
  if (name %in% c(".", "..") ||
      startsWith(name, ".") ||
      grepl("..", name, fixed = TRUE) ||
      grepl("/", name, fixed = TRUE) ||
      grepl("\\", name, fixed = TRUE) ||
      grepl(":", name, fixed = TRUE) ||
      !grepl("^[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}$", name)) {
    stop(sprintf("unsafe study path component rejected: %s", name), call. = FALSE)
  }
  name
}

.pixelogy_validate_rel_path <- function(rel_path, expected_subdir) {
  if (!is.character(rel_path) || length(rel_path) != 1L) {
    stop("bundle relative path must be a single string", call. = FALSE)
  }
  if (startsWith(rel_path, "/") ||
      startsWith(rel_path, "\\") ||
      grepl("\\", rel_path, fixed = TRUE) ||
      grepl("..", rel_path, fixed = TRUE)) {
    stop(sprintf("bundle relative path failed traversal check: %s", rel_path), call. = FALSE)
  }
  prefix <- paste0(expected_subdir, "/")
  if (!startsWith(rel_path, prefix)) {
    stop(sprintf("bundle relative path '%s' must reside under '%s'", rel_path, prefix), call. = FALSE)
  }
  fname <- substring(rel_path, nchar(prefix) + 1L)
  .pixelogy_sanitize_component(fname)
  rel_path
}

# Minimal pure-base-R JSON parser fallback when `jsonlite` is not installed.
.pixelogy_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n && chars[pos] %in% c(" ", "\t", "\r", "\n")) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening quote
    out <- character(0L)
    while (pos <= n) {
      ch <- chars[pos]
      pos <<- pos + 1L
      if (ch == "\"") {
        return(paste0(out, collapse = ""))
      }
      if (ch == "\\") {
        esc <- chars[pos]
        pos <<- pos + 1L
        if (esc == "\"") out <- c(out, "\"")
        else if (esc == "\\") out <- c(out, "\\")
        else if (esc == "/") out <- c(out, "/")
        else if (esc == "b") out <- c(out, "\b")
        else if (esc == "f") out <- c(out, "\f")
        else if (esc == "n") out <- c(out, "\n")
        else if (esc == "r") out <- c(out, "\r")
        else if (esc == "t") out <- c(out, "\t")
        else if (esc == "u") {
          hex <- paste0(chars[pos:(pos + 3L)], collapse = "")
          pos <<- pos + 4L
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
        } else {
          out <- c(out, esc)
        }
      } else {
        out <- c(out, ch)
      }
    }
    stop("unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- pos
    while (pos <= n && grepl("^[0-9eE.+\\-]$", chars[pos])) {
      pos <<- pos + 1L
    }
    as.numeric(paste0(chars[start:(pos - 1L)], collapse = ""))
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    res <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(res)
    }
    repeat {
      skip_ws()
      res[[length(res) + 1L]] <- parse_value()
      skip_ws()
      if (pos <= n && chars[pos] == ",") {
        pos <<- pos + 1L
      } else if (pos <= n && chars[pos] == "]") {
        pos <<- pos + 1L
        break
      } else {
        stop("malformed JSON array", call. = FALSE)
      }
    }
    res
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    res <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(res)
    }
    repeat {
      skip_ws()
      key <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") stop("expected ':' in JSON object", call. = FALSE)
      pos <<- pos + 1L
      skip_ws()
      res[[key]] <- parse_value()
      skip_ws()
      if (pos <= n && chars[pos] == ",") {
        pos <<- pos + 1L
      } else if (pos <= n && chars[pos] == "}") {
        pos <<- pos + 1L
        break
      } else {
        stop("malformed JSON object", call. = FALSE)
      }
    }
    res
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("unexpected end of JSON input", call. = FALSE)
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      pos <<- pos + 4L
      return(NULL)
    }
    parse_number()
  }

  parse_value()
}

.pixelogy_read_json <- function(json_path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(json_path, simplifyVector = FALSE))
  }
  text <- paste(readLines(json_path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .pixelogy_parse_json_base(text)
}

.pixelogy_sha256_file <- function(file_path) {
  if (requireNamespace("openssl", quietly = TRUE)) {
    con <- file(file_path, open = "rb")
    on.exit(close(con), add = TRUE)
    return(tolower(trimws(paste0(as.character(openssl::sha256(con)), collapse = ""))))
  }
  if (requireNamespace("digest", quietly = TRUE)) {
    return(tolower(trimws(paste0(as.character(digest::digest(file = file_path, algo = "sha256")), collapse = ""))))
  }
  sha_bin <- Sys.which("sha256sum")
  if (nzchar(sha_bin)) {
    out <- system2(sha_bin, file_path, stdout = TRUE, stderr = FALSE)
    if (length(out) >= 1L) {
      return(tolower(trimws(strsplit(trimws(out[1L]), "[[:space:]]+")[[1L]][1L])))
    }
  }
  shasum_bin <- Sys.which("shasum")
  if (nzchar(shasum_bin)) {
    out <- system2(shasum_bin, c("-a", "256", file_path), stdout = TRUE, stderr = FALSE)
    if (length(out) >= 1L) {
      return(tolower(trimws(strsplit(trimws(out[1L]), "[[:space:]]+")[[1L]][1L])))
    }
  }
  NA_character_
}

#' Read a `.pixelogy-study` workspace directory into R.
#'
#' @param path Path to a `.pixelogy-study` directory.
#' @param load_masks Logical; if TRUE and `tiff` package is installed, load TIFF masks.
#' @return A list with `manifest`, `tables` (named list of data.frames), `masks`, and `study_dir`.
read_pixelogy_study <- function(path, load_masks = TRUE) {
  if (!dir.exists(path) || .pixelogy_is_symlink(path)) {
    stop(sprintf("study path '%s' must be an existing non-symlink directory", path), call. = FALSE)
  }
  manifest_path <- file.path(path, "study.json")
  if (!file.exists(manifest_path) || .pixelogy_is_symlink(manifest_path)) {
    stop(sprintf("study.json missing or symlink at '%s'", manifest_path), call. = FALSE)
  }

  manifest <- .pixelogy_read_json(manifest_path)
  if (!identical(manifest$schema_version, STUDY_SCHEMA_VERSION)) {
    stop(
      sprintf("unsupported schema_version '%s' (expected '%s')",
              as.character(manifest$schema_version), STUDY_SCHEMA_VERSION),
      call. = FALSE
    )
  }
  .pixelogy_sanitize_component(as.character(manifest$study_id))

  tables <- list()
  for (tbl in manifest$tables) {
    tid <- .pixelogy_sanitize_component(as.character(tbl$table_id))
    rel <- .pixelogy_validate_rel_path(as.character(tbl$relative_path), "tables")
    tpath <- file.path(path, rel)
    if (!file.exists(tpath) || .pixelogy_is_symlink(tpath)) {
      stop(sprintf("table file missing or symlink: %s", tpath), call. = FALSE)
    }
    tables[[tid]] <- utils::read.csv(tpath, stringsAsFactors = FALSE, check.names = FALSE)
  }

  masks <- list()
  has_tiff <- requireNamespace("tiff", quietly = TRUE)
  for (msk in manifest$masks) {
    mid <- .pixelogy_sanitize_component(as.character(msk$mask_id))
    rel <- .pixelogy_validate_rel_path(as.character(msk$relative_path), "masks")
    mpath <- file.path(path, rel)
    if (!file.exists(mpath) || .pixelogy_is_symlink(mpath)) {
      stop(sprintf("mask file missing or symlink: %s", mpath), call. = FALSE)
    }
    if (isTRUE(load_masks) && has_tiff) {
      masks[[mid]] <- tiff::readTIFF(mpath, as.is = TRUE)
    } else {
      masks[[mid]] <- list(
        path = mpath,
        width = msk$width,
        height = msk$height,
        dtype = msk$dtype,
        sha256 = msk$sha256
      )
    }
  }

  list(
    study_dir = normalizePath(path, mustWork = TRUE),
    manifest = manifest,
    tables = tables,
    masks = masks
  )
}

#' Verify schema, path safety, symlink refusal, and SHA-256 integrity of a `.pixelogy-study` bundle.
#'
#' @param path Path to a `.pixelogy-study` directory.
#' @return A list with `valid`, `schema_version`, `study_id`, counts, and `errors`.
verify_pixelogy_study <- function(path) {
  errors <- character(0L)
  if (!dir.exists(path) || .pixelogy_is_symlink(path)) {
    return(list(valid = FALSE, errors = sprintf("invalid or symlink study directory: %s", path)))
  }
  manifest_path <- file.path(path, "study.json")
  if (!file.exists(manifest_path) || .pixelogy_is_symlink(manifest_path)) {
    return(list(valid = FALSE, errors = sprintf("missing or symlink study.json: %s", manifest_path)))
  }

  manifest <- .pixelogy_read_json(manifest_path)
  if (!identical(manifest$schema_version, STUDY_SCHEMA_VERSION)) {
    errors <- c(errors, sprintf("unsupported schema_version: %s", as.character(manifest$schema_version)))
  }

  for (sub in c("masks", "tables", "exports")) {
    sp <- file.path(path, sub)
    if (.pixelogy_is_symlink(sp)) {
      errors <- c(errors, sprintf("symlink refused for subdir: %s", sp))
    }
  }

  for (src in manifest$sources) {
    if (!isTRUE(src$read_only)) {
      errors <- c(errors, sprintf("source '%s' is not marked read_only=TRUE", as.character(src$source_id)))
    }
  }

  check_artifact <- function(rel, subdir, expected_sha, label) {
    ok_rel <- tryCatch(.pixelogy_validate_rel_path(as.character(rel), subdir), error = function(e) {
      errors <<- c(errors, sprintf("%s: %s", label, conditionMessage(e)))
      NULL
    })
    if (is.null(ok_rel)) return(invisible(NULL))
    fpath <- file.path(path, ok_rel)
    if (!file.exists(fpath) || .pixelogy_is_symlink(fpath)) {
      errors <<- c(errors, sprintf("%s: missing or symlink at %s", label, fpath))
      return(invisible(NULL))
    }
    actual_sha <- .pixelogy_sha256_file(fpath)
    if (is.na(actual_sha)) {
      errors <<- c(errors, sprintf("%s: unable to compute SHA-256 (install openssl/digest)", label))
    } else if (!identical(tolower(actual_sha), tolower(as.character(expected_sha)))) {
      errors <<- c(errors, sprintf("%s: sha256 mismatch (expected %s, got %s)", label, expected_sha, actual_sha))
    }
  }

  for (msk in manifest$masks) {
    check_artifact(msk$relative_path, "masks", msk$sha256, paste0("mask ", msk$mask_id))
  }
  for (tbl in manifest$tables) {
    check_artifact(tbl$relative_path, "tables", tbl$sha256, paste0("table ", tbl$table_id))
  }
  for (exp in manifest$exports) {
    check_artifact(exp$relative_path, "exports", exp$sha256, paste0("export ", exp$name))
  }

  list(
    valid = length(errors) == 0L,
    schema_version = as.character(manifest$schema_version),
    study_id = as.character(manifest$study_id),
    checked_masks = length(manifest$masks),
    checked_tables = length(manifest$tables),
    checked_exports = length(manifest$exports),
    errors = errors
  )
}
