# Load libraries
library(colorspace)
library(cowplot)
library(data.table)
library(tidyverse)
library(stringr)
library(data.table)
library(utils)
library(igraph)
library(rgbif)

get_first_author <- function(x) {
  ifelse(is.na(x), NA_character_,
         
         {
           x <- str_trim(x)
           
           # normalize "and" into comma
           x <- str_replace_all(x, "\\band\\b", ",")
           
           # split on comma and take first author chunk
           first <- str_split(x, ",\\s*")[[1]][1]
           
           first <- str_trim(first)
           first
         })
}

is_institution <- function(x) {
  if (is.na(x) || x == "") return(TRUE)
  
  keywords <- c(
    "university","institute","department","center","centre",
    "agency","survey","laboratory","lab","program","programme",
    "society","association","committee","organization"
  )
  
  no_person_pattern <- !str_detect(x, ",") & !str_detect(x, "[A-Z]\\.")
  keyword_hit <- str_detect(str_to_lower(x), paste(keywords, collapse="|"))
  
  return(no_person_pattern | keyword_hit)
}

get_gbif_taxonomy <- function(name) {
  res <- name_backbone(name = name)
  
  if (is.null(res$usageKey)) return(NULL)
  
  return(data.table(
    scientific_name = name,
    kingdom = res$kingdom,
    phylum  = res$phylum,
    class   = res$class,
    order   = res$order,
    family  = res$family
  ))
}

clean_author <- function(x) {
  if (is.na(x)) return(NA_character_)
  
  x <- str_trim(x)
  
  is_comma <- str_detect(x, ",")
  split_comma <- str_split_fixed(x, ",", 2)
  
  last_comma <- str_trim(split_comma[,1])
  first_comma <- str_trim(split_comma[,2])
  
  words <- str_split(x, "\\s+")
  last_space <- sapply(words, function(w) tail(w, 1))
  first_space <- sapply(words, function(w) paste(head(w, -1), collapse = " "))
  
  last <- ifelse(is_comma, last_comma, last_space)
  first_part <- ifelse(is_comma, first_comma, first_space)
  
  # Extract initials cleanly
  initials <- str_extract_all(first_part, "[A-Za-z]") |> 
    sapply(paste0, collapse = "")
  
  out <- paste0(last, ", ", initials)
  out <- str_squish(out)
  
  return(out)
}

my_raw_files <- list.files("../output/", pattern = "raw", full.names = TRUE)
my_raw_file_list <- list()

for(i in 1:length(my_raw_files)){
  my_raw_file_list[[i]] <- data.table::fread(my_raw_files[i])
}
my_raw_biblio <- data.table::rbindlist(my_raw_file_list, fill = TRUE) %>%
  dplyr::select(title, author, year, journal_title, volume, issue, pages, doi, ssa_file,
                issn, eissn, wos_categories, subject_1)

top_disciplines <- my_raw_biblio %>%
  dplyr::group_by(subject_1) %>%
  dplyr::mutate(numCites = n()) %>%
  dplyr::ungroup() %>%
  dplyr::select(subject_1, numCites) %>% unique() %>%
  dplyr::arrange(numCites)
tail(top_disciplines, 10)

top_journals <- my_raw_biblio %>%
  dplyr::group_by(journal_title) %>%
  dplyr::mutate(numCites = n()) %>%
  dplyr::ungroup() %>%
  dplyr::select(journal_title, numCites) %>% unique() %>%
  dplyr::arrange(numCites)
tail(top_journals, 10)

top_authors <- my_raw_biblio %>%
  dplyr::group_by(author) %>%
  dplyr::mutate(numCites = n()) %>%
  dplyr::ungroup() %>%
  dplyr::select(author, numCites) %>% unique() %>%
  dplyr::arrange(numCites)
tail(top_authors, 10)

# Clean up the authorship column to remove et al. etc.
my_raw_biblio[, author_first := vapply(author, get_first_author, character(1))]
my_raw_biblio[, author_clean := vapply(author_first, clean_author, character(1))]
my_raw_biblio <- my_raw_biblio[!sapply(author_first, is_institution)]
my_raw_biblio <- my_raw_biblio[
  !grepl("[A-Z]{3,}", author_clean) &   # blocks "TAEKellerMC"
    !grepl(";", author_clean) &
    !grepl(" and ", author_clean, ignore.case = TRUE)
]

my_raw_biblio[
  nchar(author_clean) > 30 | grepl("[A-Z]{2,}[a-z]+[A-Z]{2,}", author_clean),
  unique(author)
]

# Parse the filename into metadata
my_raw_biblio[, file_base := basename(ssa_file)]
pattern <- "^([A-Z][a-z]+)_([a-z]+(?:_[a-z]+)*)_([A-Z]+)\\d+_(\\d{2})_(\\d{2})_(\\d{4})"
parsed <- str_match(my_raw_biblio$file_base, pattern)
my_raw_biblio[, `:=`(
  genus   = parsed[,2],
  epithet = parsed[,3],   # may contain underscores
  doc_code = parsed[,4],
  month   = parsed[,5],
  day     = parsed[,6],
  ref_year    = parsed[,7]
)]
my_raw_biblio[, scientific_name := paste(
  genus,
  str_replace_all(epithet, "_", " ")
)]

# Handle scientific names
name_parts <- str_split(my_raw_biblio$scientific_name, " ")
my_raw_biblio[, species := sapply(name_parts, function(x) x[2])]
my_raw_biblio[, subspecies := sapply(name_parts, function(x) ifelse(length(x) >= 3, x[3], NA))]
my_raw_biblio[str_count(scientific_name, " ") == 2, .N]

unique_species <- unique(my_raw_biblio$scientific_name)
tax_list <- lapply(unique_species, get_gbif_taxonomy)
tax_dt <- rbindlist(tax_list, fill = TRUE)
my_raw_biblio <- merge(my_raw_biblio, tax_dt, by = "scientific_name", all.x = TRUE)

my_raw_biblio_final <- my_raw_biblio %>%
  dplyr::select(phylum, class, order, family, scientific_name, subspecies,
                doc_code, month, day, file_base, author_clean, year, title, ref_year,
                journal_title, issn, eissn,
                volume, issue, pages, doi)

# Validate again human annotations
my_human_ann <- read.csv("../data/pdfs/PDFSForHumanAnnotation/HumanAnnotations.csv") %>%
  dplyr::mutate(Venue.Journal = stringr::str_to_upper(Venue.Journal)) %>%
  dplyr::filter(Venue.Journal %in% my_raw_biblio_final$journal_title) %>%
  dplyr::filter(Valid.PDF == "Yes",
                !is.na(Author..First..Middle..Last.),
                Author..First..Middle..Last. != "",
                Author..First..Middle..Last. != " ") %>%
  dplyr::group_by(Species.Name, Title.of.Article) %>%
  dplyr::slice_head(n = 1) %>%
  dplyr::ungroup() %>%
  data.table::as.data.table()

normalize_text <- function(x) {
  x |>
    stringr::str_to_lower() |>
    stringr::str_squish() |>
    gsub("[[:punct:]]", "", x = _) |>
    gsub("\\s+", " ", x = _)
}

my_human_ann[, author_clean := vapply(Author..First..Middle..Last., clean_author, character(1))]
my_human_ann <- my_human_ann[!sapply(Author..First..Middle..Last., is_institution)]
my_human_ann <- my_human_ann %>%
  dplyr::select(fileName, Species.Name, Year, Venue.Journal, author_clean) %>% unique() %>%
  dplyr::mutate(
    author_clean = normalize_text(author_clean),
    Venue.Journal = normalize_text(Venue.Journal),
    ref_id = paste(Year, Venue.Journal, author_clean, sep = " | ")
  )

my_raw_biblio_comparison <- my_raw_biblio_final %>%
  dplyr::select(file_base, scientific_name, year, journal_title, author_clean) %>%
  dplyr::mutate(file_base = sub("\\.pdf_extract\\.json$", "", file_base)) %>%
  dplyr::filter(scientific_name %in% my_human_ann$Species.Name) %>%
  dplyr::mutate(
    author_clean = normalize_text(author_clean),
    journal_title = normalize_text(journal_title),
    ref_id = paste(year, journal_title, author_clean, sep = " | ")
  )


human_sets <- my_human_ann %>%
  dplyr::group_by(fileName) %>%
  dplyr::summarise(human_refs = list(unique(ref_id)))

gpt_sets <- my_raw_biblio_comparison %>%
  dplyr::group_by(file_base) %>%
  dplyr::summarise(gpt_refs = list(unique(ref_id)))

compare_df <- inner_join(human_sets, gpt_sets, by = c("fileName" = "file_base"))

strict_precision <- function(gpt, human) {
  length(intersect(gpt, human)) / length(gpt)
}

strict_recall <- function(gpt, human) {
  length(intersect(gpt, human)) / length(human)
}

library(stringdist)

fuzzy_match_rate <- function(human, gpt, threshold = 0.1) {
  mean(sapply(human, function(h) {
    any(stringdist(h, gpt, method = "jw") < threshold)
  }))
}

fuzzy_precision <- function(gpt, human, threshold = 0.1) {
  mean(sapply(human, function(h) {
    any(stringdist(h, gpt, method = "jw") < threshold)
  }))
}

compare_df$fuzzy_recall <- mapply(
  fuzzy_match_rate,
  compare_df$human_refs,
  compare_df$gpt_refs
)

compare_df$fuzzy_precision <- mapply(
  fuzzy_precision,
  compare_df$human_refs,
  compare_df$gpt_refs
)

fuzzy_match_rate_1to1 <- function(human, gpt, threshold = 0.1) {
  
  if (length(human) == 0 || length(gpt) == 0) return(0)
  
  gpt_used <- rep(FALSE, length(gpt))
  matches <- 0
  
  for (h in human) {
    dists <- stringdist(h, gpt, method = "jw")
    
    # ignore already-matched gpt items
    dists[gpt_used] <- Inf
    
    best_idx <- which.min(dists)
    
    if (length(best_idx) > 0 && dists[best_idx] < threshold) {
      matches <- matches + 1
      gpt_used[best_idx] <- TRUE
    }
  }
  
  matches / length(human)
}

compare_df$strict_precision <- mapply(strict_precision,
                               compare_df$gpt_refs,
                               compare_df$human_refs)

compare_df$strict_recall <- mapply(strict_recall,
                            compare_df$gpt_refs,
                            compare_df$human_refs)

compare_df$fuzzy_recall_1to1 <- mapply(
  fuzzy_match_rate_1to1,
  compare_df$human_refs,
  compare_df$gpt_refs
)

plots_df <- compare_df %>%
  dplyr::select(fileName,
                fuzzy_recall,
                fuzzy_precision,
                strict_precision,
                strict_recall) %>%
  tidyr::pivot_longer(cols = -fileName,
                      names_to = "metric",
                      values_to = "value")
plots_df$metric <- factor(plots_df$metric,
                          levels = c("strict_recall", "fuzzy_recall",
                                     "strict_precision", "fuzzy_precision"))

ggplot()+
  geom_boxplot(plots_df,
               mapping = aes(x = metric, y = value, fill = metric))+
  scale_fill_manual(values = c("fuzzy_precision" = "#e69f00",
                               "strict_precision" = "#d55e00",
                               "fuzzy_recall" = "#56b4e9",
                               "strict_recall" = "#0072b2"))+
  scale_x_discrete(labels = c("Strict\nRecall", "Fuzzy\nRecall",
                              "Strict\nPrecision", "Fuzzy\nPrecision"))+
  labs(x = "Performance Metric", y = "Metric Value")+
  cowplot::theme_half_open()+
  cowplot::background_grid()+
  theme(plot.background = element_rect(fill = "white", color = "white"),
        axis.text = element_text(size = 16),
        axis.title = element_text(size = 20),
        legend.position = "none")
cowplot::ggsave2("metrics.png", dpi = 400, height = 4, width = 6)


# Group by document and get unique authors
authors_by_doc <- my_raw_biblio[, .(
  authors = unique(author_clean),
  scientific_name = unique(scientific_name),
  kingdom = unique(kingdom),
  phylum  = unique(phylum),
  class   = unique(class),
  order   = unique(order),
  family  = unique(family)
), by = ssa_file]

# Generate co-citation pairs
edges <- authors_by_doc[, {
  a <- unique(authors)
  a <- a[!is.na(a) & a != ""]
  
  if (length(a) < 2) {
    NULL
  } else {
    pairs <- t(combn(a, 2))
    
    data.table(
      author1 = pairs[,1],
      author2 = pairs[,2],
      scientific_name = scientific_name,
      kingdom = kingdom,
      phylum  = phylum,
      class   = class,
      order   = order,
      family  = family
    )
  }
}, by = ssa_file]

# Weight the edges
edge_list <- edges[, .N, by = .(
  author1, author2,
  scientific_name, family, order, class
)]
setnames(edge_list, "N", "weight")

# Build node metadata
node_data <- my_raw_biblio[, .(
  n_docs = .N,
  taxa = list(unique(scientific_name)),
  families = list(unique(family)),
  orders = list(unique(order)),
  classes = list(unique(class)),
  phyla = list(unique(phylum))
), by = author_clean]
setnames(node_data, "author_clean", "name")
node_data[, dominant_class := names(sort(table(unlist(classes)), decreasing=TRUE))[1], by = name]
node_data[, dominant_phylum := names(sort(table(unlist(phyla)), decreasing=TRUE))[1], by = name]
node_data <- node_data %>%
  dplyr::select(name, n_docs, dominant_class, dominant_phylum)

write.csv(node_data, "../output/node_data.csv")
write.csv(edge_list, "../output/graph_edges.csv")

# Create a graph
g <- graph_from_data_frame(edge_list, directed = FALSE, vertices = node_data)
giant <- induced_subgraph(
  g,
  which(components(g)$membership == which.max(components(g)$csize))
)
write_graph(giant, file = "../output/coauthorship.gexf", format = "graphml")

# Create a word cloud of journals
library(ggwordcloud)

my_journals <- my_raw_biblio %>%
  dplyr::group_by(journal_title) %>%
  dplyr::mutate(n = n()) %>%
  dplyr::ungroup() %>%
  dplyr::select(journal_title, n) %>%
  dplyr::filter(n > 15) %>%
  unique()

ggplot(my_journals, mapping = aes(label = journal_title,
                                  size = n,
                                  color = factor(sample.int(10, nrow(my_journals), replace = TRUE))))+
  geom_text_wordcloud()+
  colorspace::scale_color_discrete_qualitative(palette = "Harmonic")+
  theme_minimal()
cowplot::ggsave2("../output/wordcloud.png", dpi = 400, height = 11, width = 8)


