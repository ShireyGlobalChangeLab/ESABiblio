# ESABiblio
A bibliographic resource for peer-reviewed literature used to inform Endangered Species Act rulemaking. The directories contain relevant data and scripts as follows:

```bash
├──biblio
│   ├──ESA_biblio.csv: a .csv file containing the bibliographic references extracted from ESA-related documentation.
├── scripts
│   ├──ECOSScraper.ipynb: the scraping code to interface with the ESA ECOS website and obtain PDF files.
│   ├── GPTSCraper.ipynb: the code used to chat with ChatGPT to obtain extractions of references from ESA documents; note that a valid API key is required to use this script.
│   ├── Process...JSONs.R: the R scripts used to process GPT-output JSON files for the bibliography.
│   └── VisualizeBibliography.R: the R script used to make the visualizations for publication.
```
