# install_packages.R
# Script to install R packages required for signal lab codebase

required_packages <- c(
  "tidyverse",      # Data manipulation & plotting
  "caret",          # Machine learning interface
  "randomForest",   # Random forest model
  "xgboost",        # Gradient boosting model
  "shiny",          # Dashboard framework
  "shinydashboard", # Dashboard styling
  "xts",            # Time series objects
  "quantmod",       # Financial indicators
  "TTR",            # Technical trading rules
  "e1071"           # Support functions for caret
)

install_if_missing <- function(pkg) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE, repos = "https://cloud.r-project.org")
  }
}

print("Checking and installing R dependencies...")
invisible(lapply(required_packages, install_if_missing))
print("All R packages checked/installed successfully!")
