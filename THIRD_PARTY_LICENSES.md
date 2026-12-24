# Third-Party Licenses & Primary Source Attributions

Machine Learning Dojo builds upon the following open-source libraries, public datasets, and authoritative open-access academic works. Full structured metadata and DOIs are maintained in `registry/provenance.json` and `datasets/MANIFEST.json`.

## 1. Bundled Public Benchmark Datasets

| Dataset | Original Creators & Paper | Upstream Repository & ID | License |
|---|---|---|---|
| **Diabetes Clinical Progression** (`diabetes_data_raw.csv.gz`, `diabetes_target.csv.gz`) | B. Efron, T. Hastie, I. Johnstone, R. Tibshirani (2004), *Least Angle Regression*, Annals of Statistics 32(2):407–451, DOI: `10.1214/009053604000000067` | `scikit-learn` (`sklearn/datasets/data/`) | BSD-3-Clause |
| **Breast Cancer Wisconsin (Diagnostic)** (`breast_cancer.csv`) | W. H. Wolberg, W. N. Street, O. L. Mangasarian (1995), *Operations Research* 43(4):570–577 | UCI ML Repository ID 17 (DOI: `10.24432/C5DW2B`) via `scikit-learn` | CC BY 4.0 / BSD-3-Clause |
| **Wine Cultivar Chemical Analysis** (`wine_data.csv`) | S. Aeberhard, M. Forina (1992); Aeberhard, Coomans, De Vel (1994), *Pattern Recognition* 27(8):1065–1077 | UCI ML Repository ID 109 (DOI: `10.24432/C5PC7J`) via `scikit-learn` | CC BY 4.0 / BSD-3-Clause |
| **Wine Quality — Red Vinho Verde** (`winequality-red.csv`) | P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis (2009), *Decision Support Systems* 47(4):547–553, DOI: `10.1016/j.dss.2009.05.016` | UCI ML Repository ID 186 (DOI: `10.24432/C56S3T`) | CC BY 4.0 |
| **Optical Recognition of Handwritten Digits** (`digits.csv.gz`) | E. Alpaydin, C. Kaynak (1998), Bogazici University / NIST | UCI ML Repository ID 80 via `scikit-learn` | CC BY 4.0 / BSD-3-Clause |
| **Tiny Shakespeare Corpus** (`tinyshakespeare_input.txt`) | William Shakespeare (Public Domain dramatic works, ~1590–1613), curated by Andrej Karpathy (`char-rnn` / `nanoGPT`) | `github.com/karpathy/char-rnn` | Public Domain (Text) / MIT (Repo) |

## 2. Open-Source Software Libraries

- **React** — MIT License (Meta Platforms, Inc.)
- **Vite** — MIT License (Evan You & Vite Contributors)
- **TypeScript** — Apache-2.0 License (Microsoft)
- **Apache ECharts** — Apache-2.0 License (Apache Software Foundation) — powers interactive real-computation visualizations
- **KaTeX** — MIT License (Khan Academy) — renders canonical LaTeX mathematical formulations
- **CodeMirror 6** (`@codemirror/*`) — MIT License (Marijn Haverbeke & Contributors) — Python code editor
- **Lucide Icons** (`lucide-react`) — ISC License
- **Pyodide** — Mozilla Public License 2.0 (MPL-2.0) — WebAssembly CPython + NumPy runtime for zero-install browser execution
- **NumPy** — BSD-3-Clause License — numerical linear algebra foundation

## 3. Authoritative Open-Access Textbooks, Papers & Guides (Referenced by Link Only)

No copyrighted book text is redistributed in this repository. All textbook and journal references link directly to the authors' official free editions, arXiv preprints, DOI resolvers, or open-licensed publications:

- **Stanford CS229 Lecture Notes** — Andrew Ng & Tengyu Ma (Free official course notes, Stanford University)
- **An Introduction to Statistical Learning with Applications in Python (ISLP)** — G. James, D. Witten, T. Hastie, R. Tibshirani, J. Taylor (Free official web PDF via authors at statlearning.com)
- **The Elements of Statistical Learning (2nd ed., ESLII)** — T. Hastie, R. Tibshirani, J. Friedman (Free official web PDF via Stanford authors)
- **Mathematics for Machine Learning** — M. P. Deisenroth, A. A. Faisal, C. S. Ong (Free official draft PDF via mml-book.com)
- **Pattern Recognition and Machine Learning (PRML)** — C. M. Bishop (Free official PDF via Microsoft Research)
- **Deep Learning** — I. Goodfellow, Y. Bengio, A. Courville (Free official HTML edition at deeplearningbook.org)
- **Dive into Deep Learning (d2l.ai)** — A. Zhang, Z. C. Lipton, M. Li, A. J. Smola (CC BY-SA 4.0 text / modified MIT code)
- **Distill.pub** — *Why Momentum Really Works* by Gabriel Goh (2017, CC BY 4.0, DOI: `10.23915/distill.00006`)
- **micrograd** — Andrej Karpathy (MIT License, `github.com/karpathy/micrograd`)
- **The Annotated Transformer** — Harvard NLP (`github.com/harvardnlp/annotated-transformer`, MIT License)
- **The Illustrated Transformer** — Jay Alammar (`jalammar.github.io/illustrated-transformer/`)
- **scikit-learn User Guide & Reference Datasets** — F. Pedregosa et al. (2011), *JMLR* 12:2825–2830 (BSD-3-Clause)
- **Foundational Peer-Reviewed Papers & Open-Access Preprints (Cited by DOI / arXiv ID Only)**:
  - K. Pearson (1901), *On Lines and Planes of Closest Fit to Systems of Points in Space*, Philosophical Magazine 2(11):559–572, DOI `10.1080/14786440109462720`
  - R. A. Fisher (1936), *The Use of Multiple Measurements in Taxonomic Problems*, DOI `10.1111/j.1469-1809.1936.tb02137.x`
  - D. R. Cox (1958), *The Regression Analysis of Binary Sequences*, DOI `10.1111/j.2517-6161.1958.tb00292.x`
  - B. T. Polyak (1964), *Some methods of speeding up the convergence of iteration methods*, DOI `10.1016/0041-5553(64)90137-5`
  - A. E. Hoerl & R. W. Kennard (1970), *Ridge Regression*, DOI `10.1080/00401706.1970.10488634`
  - S. P. Lloyd (1982), *Least Squares Quantization in PCM*, DOI `10.1109/TIT.1982.1056489`
  - L. Breiman, J. H. Friedman, R. A. Olshen & C. J. Stone (1984), *Classification and Regression Trees (CART)*, Wadsworth / Chapman & Hall, DOI `10.1201/9781315139470`
  - D. E. Rumelhart, G. E. Hinton & R. J. Williams (1986), *Learning representations by back-propagating errors*, DOI `10.1038/323533a0`
  - C. Cortes & V. Vapnik (1995), *Support-Vector Networks*, DOI `10.1023/A:1022627411411`
  - R. Tibshirani (1996), *Regression Shrinkage and Selection via the Lasso*, DOI `10.1111/j.2517-6161.1996.tb02080.x`
  - Y. LeCun, L. Bottou, Y. Bengio & P. Haffner (1998), *Gradient-Based Learning Applied to Document Recognition*, DOI `10.1109/5.726791`
  - L. Breiman (2001), *Random Forests*, DOI `10.1023/A:1010933404324`
  - J. H. Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*, DOI `10.1214/aos/1013203451`
  - B. Efron, T. Hastie, I. Johnstone & R. Tibshirani (2004), *Least Angle Regression*, DOI `10.1214/009053604000000067`
  - D. P. Kingma & J. Ba (2015), *Adam: A Method for Stochastic Optimization*, `arXiv:1412.6980`
  - K. He, X. Zhang, S. Ren & J. Sun (2016), *Deep Residual Learning for Image Recognition*, `arXiv:1512.03385`
  - D. Hendrycks & K. Gimpel (2016), *Gaussian Error Linear Units (GELUs)*, `arXiv:1606.08415`
  - J. L. Ba, J. R. Kiros & G. E. Hinton (2016), *Layer Normalization*, `arXiv:1607.06450`
  - I. Loshchilov & F. Hutter (2017), *SGDR: Stochastic Gradient Descent with Warm Restarts*, `arXiv:1608.03983`
  - A. Vaswani et al. (2017), *Attention Is All You Need*, `arXiv:1706.03762`
  - R. Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*, `arXiv:2002.04745`
  - A. P. Dempster, N. M. Laird & D. B. Rubin (1977), *Maximum Likelihood from Incomplete Data via the EM Algorithm*, DOI `10.1111/j.2517-6161.1977.tb01600.x`
  - C. Guo, G. Pleiss, Y. Sun & K. Q. Weinberger (2017), *On Calibration of Modern Neural Networks*, `arXiv:1706.04599`
  - S. M. Lundberg & S.-I. Lee (2017), *A Unified Approach to Interpreting Model Predictions (SHAP)*, `arXiv:1705.07874`
  - Y. Bengio, R. Ducharme, P. Vincent & C. Jauvin (2003), *A Neural Probabilistic Language Model*, JMLR Vol. 3
  - A. Radford et al. (2019), *Language Models are Unsupervised Multitask Learners (GPT-2)*, OpenAI Technical Report
  - A. Karpathy (2023), *nanoGPT*, MIT License (`github.com/karpathy/nanoGPT`)
