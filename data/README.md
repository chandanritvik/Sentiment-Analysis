# Data

`E-Commerce Reviews.csv` (at the repository root) is the public **Women's
E-Commerce Clothing Reviews** dataset, originally published on Kaggle:

> https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

It contains 23,486 anonymised reviews of women's clothing, with a 1-5 star
rating, a recommendation flag, and product metadata (department, class,
division).

Columns used by this project:

| Column | Use |
|---|---|
| `Title`, `Review Text` | combined into the modelling `text` field |
| `Rating` | target: binary (1-2 vs 4-5) and ordinal (1-5) |
| `Recommended IND` | EDA only |
| `Division/Department/Class Name` | EDA only |

The file is committed unchanged, exactly as originally uploaded, for
reproducibility. It is 8.5 MB; if that is a problem for your fork, replace it
with a download step and add the file to `.gitignore`.
