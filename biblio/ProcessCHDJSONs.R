library(tidyverse)
library(jsonlite)

# FUNCTION: read_refs
# Sometimes GPT output a slightly differently structured JSON so this accounts for that. This
# function will also skip non-JSONs.
read_refs <- function(path) {
  tryCatch({
    x <- jsonlite::fromJSON(path, flatten = TRUE)
    
    if (is.list(x) && "references" %in% names(x)) x <- x$references
    
    if (!is.data.frame(x)) return(NULL)
    
    as_tibble(x)
  }, error = function(e) NULL)
}

# FUNCTION: split_authors
# Take a list of authors that may have various delimiters and returns the parsed
# author names.
split_authors <- function(a) {
  if (is.null(a) || length(a) == 0 || all(is.na(a))) return(character())
  if (length(a) > 1) return(str_trim(a))
  
  s <- a[[1]]
  if (is.na(s) || !nzchar(s)) return(character())
  s <- str_squish(s)
  
  # 1) Semicolons explicitly separate authors
  if (str_detect(s, ";")) {
    parts <- str_split(s, "\\s*;\\s*", simplify = FALSE)[[1]]
    return(str_trim(parts[nzchar(str_trim(parts))]))
  }
  
  # Helper: does it look like "Surname, A. B."?
  pat_last_init <- "\\b[[:alpha:]][[:alpha:]'’-]+,\\s*(?:[[:upper:]]\\.)+(?:\\s*[[:upper:]]\\.)*"
  
  # 2) If it’s a sequence like "Quimby, D. C., Smith, A. B., Jones, C."
  # split at ", " only when the next chunk starts a new "Surname, Initials"
  if (str_detect(s, pat_last_init)) {
    parts <- str_split(s, ",\\s+(?=[[:alpha:]][[:alpha:]'’-]+,\\s*(?:[[:upper:]]\\.))", simplify = FALSE)[[1]]
    # Re-join "Surname, Initials" pieces (because the split leaves "Surname" separated from its initials)
    out <- character()
    i <- 1
    while (i <= length(parts)) {
      if (i < length(parts) && !str_detect(parts[i], "\\.") && str_detect(parts[i + 1], "^(?:[[:upper:]]\\.)")) {
        out <- c(out, paste(parts[i], parts[i + 1], sep = ", "))
        i <- i + 2
      } else {
        out <- c(out, parts[i])
        i <- i + 1
      }
    }
    out <- str_trim(out)
    return(out[nzchar(out)])
  }
  
  # 3) Otherwise treat as "First Last, First Last, ..."
  parts <- str_split(s, ",\\s+(?=[[:upper:]][[:lower:]]{2,})", simplify = FALSE)[[1]]
  parts <- str_trim(parts)
  parts[nzchar(parts)]
}

# Iterate over SSAs to process authorship.
my_ssa_files <- list.files("../data/pdfs/CHDs_out", pattern = "*.json", full.names = TRUE)

my_ssa_authors <- lapply(my_ssa_files, function(f) {
  dat <- read_refs(f)
  if (is.null(dat)) return(NULL)
  
  dat %>%
    mutate(ref_id = row_number(),
           authors = map(authors, split_authors),
           ssa_file = f) %>%
    unnest_longer(authors, values_to = "author") %>%
    relocate(ref_id, .before = title)
})
my_ssa_authors <- data.table::rbindlist(my_ssa_authors, fill = TRUE) %>%
  mutate(across(where(is.list), ~ map_chr(.x, ~ jsonlite::toJSON(.x, auto_unbox = TRUE))))
write.csv(my_ssa_authors, "../output/chd_authors.csv")

# Cross-reference to SCIE, ESCI, and SSCI to filter just to peer-reviewed and indexed venues
my_scie <- data.table::fread("../data/SCIE.csv")
my_esci <- data.table::fread("../data/ESCI.csv")
my_ssci <- data.table::fread("../data/SSCI.csv")

my_venues <- data.table::rbindlist(list(my_scie, my_esci, my_ssci))

norm_journal <- function(x) {
  x %>%
    str_to_lower() %>%
    str_replace_all("&", "and") %>%
    str_replace_all("[^a-z0-9 ]", " ") %>%
    str_squish()
}

first_subject <- function(x) {
  x %>%
    str_split("\\s*[\\|,]\\s*", n = 2, simplify = TRUE) %>%
    .[, 1] %>%
    str_squish()
}

journals_ref <- my_venues %>%
  transmute(
    journal_title = `Journal title`,
    issn = ISSN,
    eissn = eISSN,
    publisher = `Publisher name`,
    wos_categories = `Web of Science Categories`,
    subject_1 = first_subject(wos_categories),
    journal_key = norm_journal(`Journal title`)
  )

refs <- my_ssa_authors %>%
  mutate(journal_key = norm_journal(journal))

final_data <- fuzzyjoin::stringdist_inner_join(
  refs,
  journals_ref,
  by = c("journal_key" = "journal_key"),
  method = "jw",
  max_dist = 0.025,
  distance_col = "dist"
) %>%
  group_by(ref_id, ssa_file) %>%
  slice_min(dist, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  select(-journal_key.x, -journal_key.y, -agency)
write.csv(final_data, "../output/chd_raw.csv", row.names = FALSE)