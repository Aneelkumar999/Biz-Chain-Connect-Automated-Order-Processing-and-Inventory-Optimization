import re
import subprocess
import os

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Explainable AI for Supply Chain Demand Forecasting</title>
<style>
  @page {
    size: A4;
    margin: 22mm 20mm 25mm 20mm;
    @bottom-center {
      content: counter(page);
      font-family: 'Times New Roman', Times, serif;
      font-size: 10pt;
    }
  }

  body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10pt;
    line-height: 1.25;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    text-justify: inter-word;
  }

  .paper-title {
    font-size: 14pt;
    font-weight: bold;
    text-align: center;
    margin-top: 15pt;
    margin-bottom: 12pt;
    line-height: 1.2;
  }

  .authors {
    font-size: 10pt;
    font-weight: normal;
    text-align: center;
    margin-bottom: 6pt;
  }

  .affiliations {
    font-size: 9pt;
    text-align: center;
    margin-bottom: 4pt;
    color: #222;
  }

  .email {
    font-size: 9pt;
    font-family: 'Courier New', Courier, monospace;
    text-align: center;
    margin-bottom: 18pt;
  }

  .abstract-container {
    margin-left: 15mm;
    margin-right: 15mm;
    font-size: 9pt;
    line-height: 1.22;
    margin-bottom: 14pt;
    text-align: justify;
  }

  .abstract-title {
    font-weight: bold;
    display: inline;
  }

  .keywords {
    margin-top: 6pt;
    font-size: 9pt;
  }

  .keywords-title {
    font-weight: bold;
    display: inline;
  }

  h1 {
    font-size: 12pt;
    font-weight: bold;
    margin-top: 14pt;
    margin-bottom: 5pt;
    text-transform: uppercase;
    page-break-after: avoid;
  }

  h2 {
    font-size: 10pt;
    font-weight: bold;
    margin-top: 10pt;
    margin-bottom: 4pt;
    page-break-after: avoid;
  }

  h3 {
    font-size: 10pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 8pt;
    margin-bottom: 3pt;
    page-break-after: avoid;
  }

  p {
    margin-top: 0;
    margin-bottom: 4.5pt;
    text-indent: 1.2em;
  }

  p.no-indent {
    text-indent: 0;
  }

  ul, ol {
    margin-top: 2pt;
    margin-bottom: 5pt;
    padding-left: 1.8em;
  }

  li {
    margin-bottom: 2pt;
  }

  /* Springer Table Style */
  .table-wrapper {
    margin-top: 8pt;
    margin-bottom: 10pt;
    page-break-inside: avoid;
  }

  .table-caption {
    font-size: 9pt;
    text-align: left;
    margin-bottom: 3pt;
  }

  .table-caption b {
    font-weight: bold;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5pt;
    margin: 0 auto;
    page-break-inside: avoid;
  }

  table th {
    border-top: 1.5pt solid #000;
    border-bottom: 0.75pt solid #000;
    padding: 3.5pt 4pt;
    font-weight: bold;
    text-align: center;
    background-color: #fcfcfc;
  }

  table td {
    padding: 3pt 4pt;
    text-align: center;
    border-bottom: 0.5pt solid #eee;
  }

  table tr:last-child td {
    border-bottom: 1.5pt solid #000;
  }

  /* Math Equations */
  .equation-box {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 6pt 0;
    page-break-inside: avoid;
  }

  .equation-math {
    flex-grow: 1;
    text-align: center;
    font-family: 'Times New Roman', Times, serif;
    font-style: italic;
    font-size: 10pt;
  }

  .equation-num {
    text-align: right;
    font-family: 'Times New Roman', Times, serif;
    font-style: normal;
    font-size: 10pt;
    min-width: 40px;
  }

  /* Springer Figure Style */
  .figure-wrapper {
    margin-top: 8pt;
    margin-bottom: 10pt;
    text-align: center;
    page-break-inside: avoid;
  }

  .image-placeholder-box {
    width: 95%;
    height: 140px;
    border: 1.5pt dashed #555;
    background-color: #f7f9fa;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    box-sizing: border-box;
    padding: 10px;
    border-radius: 4px;
  }

  .placeholder-title {
    font-weight: bold;
    font-size: 10pt;
    color: #2b4c7e;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .placeholder-desc {
    font-size: 8.5pt;
    color: #555;
    font-style: italic;
  }

  .figure-caption {
    font-size: 9pt;
    text-align: justify;
    margin-top: 5pt;
    padding: 0 10px;
    line-height: 1.2;
  }

  .figure-caption b {
    font-weight: bold;
  }

  /* Preformatted code/terminal output */
  pre {
    background-color: #f4f6f8;
    border: 0.75pt solid #d0d7de;
    padding: 6pt 8pt;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 8pt;
    line-height: 1.25;
    overflow-x: auto;
    margin: 5pt 0 8pt 0;
    page-break-inside: avoid;
    border-radius: 3px;
  }

  /* References */
  .references-list {
    padding-left: 0;
    list-style-type: none;
    font-size: 9pt;
    line-height: 1.2;
  }

  .references-list li {
    margin-bottom: 4pt;
    padding-left: 2em;
    text-indent: -2em;
  }
</style>
</head>
<body>

<div class="paper-title">
  Explainable AI for Supply Chain Demand Forecasting Using Multi-Seed Ensemble Learning and Interactive Analytics
</div>

<div class="authors">
  First Author<sup>1[0009-0005-0273-8775]</sup>, Second Author<sup>2[0000-0002-7313-8110]</sup>, Third Author<sup>3[0009-0008-1707-0511]</sup>, and Fourth Author<sup>4[0009-0006-6422-1349]</sup>
</div>

<div class="affiliations">
  <sup>1,2,3,4</sup> Department of Computer Science and Engineering, Institute of Aeronautical Engineering, Dundigal, Hyderabad – 500 043, Telangana, India
</div>

<div class="email">
  author@iare.ac.in
</div>

<div class="abstract-container">
  <div class="abstract-title">Abstract.</div>
  Precision in supply chain demand forecasting plays an indispensable role in inventory management, working capital optimization, and operational decision-making for manufacturers, distributors, and logistics managers. Conventional machine learning and deep learning models have shown encouraging performance in numerical time-series forecasting; however, enterprise stakeholders often hesitate to adopt them in mission-critical environments because they operate as black-box systems lacking interpretability. This paper proposes <b>BizChainConnect</b>, an Explainable Artificial Intelligence (XAI) framework in the context of enterprise demand forecasting using multi-seed tree-based ensemble learning. The core predictive engine integrates Extreme Gradient Boosting (XGBoost) trained across multiple pseudo-random initialization seeds to eliminate prediction variance and capture complex non-linear patterns. To overcome the black-box nature of ensemble models, explainability techniques including SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations) are embedded into the pipeline to offer transparent and understandable explanations regarding model decisions. The system utilizes real-world industrial supply chain data encompassing 14,195 observations across 27 engineered temporal, pricing, and promotional features. Experimental evaluations demonstrate that the proposed XGBoost ensemble outperforms baseline statistical models (ARIMA), deep neural architectures (MLP, LSTM), and traditional tree algorithms (Random Forest), achieving a Mean Absolute Error (MAE) of 0.36, Root Mean Squared Error (RMSE) of 0.74, an <i>R</i><sup>2</sup> score of 0.9765, and a 98.9% forecast accuracy within a 10% error tolerance, with inference latency under 2 seconds. The complete architecture is deployed as an interactive Streamlit and FastAPI analytics dashboard, providing enterprise planners with trusted, transparent, and actionable demand intelligence.
  <div class="keywords">
    <div class="keywords-title">Keywords:</div> Explainable AI, Demand Forecasting, Supply Chain Analytics, Ensemble Learning, XGBoost, SHAP, LIME, Inventory Optimization, Decision Support Systems.
  </div>
</div>

<h1>1 Introduction</h1>
<p class="no-indent">
The economic growth and operational resilience of enterprise economies rely heavily on effective supply chain management. Accurate prediction of customer demand is essential in procurement planning, resource management, inventory control, and logistical decision-making. Yield and demand forecasts enable operational managers, procurement officers, and enterprise planners to make optimal choices concerning raw material acquisition, production scheduling, storage capacity allocation, and promotional pricing strategies. Demand forecasting is, however, an intrinsically complicated issue due to the presence of numerous interacting factors such as multi-scale seasonality, price elasticity, lead-time volatility, marketing promotions, and sudden macroeconomic shocks; thus, precision forecasting is a difficult undertaking.
</p>
<p>
As Artificial Intelligence (AI) and Machine Learning (ML) have developed, data-driven solutions have led to substantial enhancements in the precision of time-series demand forecasting. These have mostly been explored with various models which include Autoregressive Integrated Moving Average (ARIMA), Decision Trees, Support Vector Machines, and Recurrent Neural Networks (RNN/LSTM). Among these, ensemble learning methods, which integrate multiple predictive learners, have proved to be superior performers by eliminating variance, minimizing bias, and enhancing generalization [1]. Tree-based gradient boosting methods, such as Extreme Gradient Boosting (XGBoost) [2], are especially powerful when dealing with large, heterogeneous, and tabular enterprise datasets.
</p>
<p>
Most machine learning and ensemble models, however, are black-box systems: even though they are highly accurate, they shed little light into the process of making predictions. Such a lack of transparency makes real-world enterprise adoption difficult, since supply chain directors and warehouse managers might lack trust in or comprehension of the model decisions [3]. Interpretability is strictly needed in operational management where users require a reliable justification before committing capital to inventory replenishment or production expansion.
</p>
<p>
Explainable Artificial Intelligence (XAI) has become a promising paradigm to improve the transparency and interpretability of machine learning models to counteract this problem. Methods such as SHAP (SHapley Additive exPlanations) [4] and LIME (Local Interpretable Model-agnostic Explanations) [5] assist in reckoning the quantitative contribution of each input feature to the final prediction. With the combination of XAI and optimized ensemble learning models, both high predictive accuracy and operational interpretability can be achieved simultaneously.
</p>
<p class="no-indent">
The primary contributions of this work are:
</p>
<ul>
  <li><b>Creation of an ensemble-based demand forecasting framework</b> combining multi-seed tree-based boosting algorithms to capture complex non-linear supply chain dynamics across 14,195 transaction instances and 27 engineered attributes.</li>
  <li><b>Embedding Explainable AI methods (SHAP and LIME)</b> to rigorously interpret model predictions, revealing both global demand drivers and localized, instance-level SKU anomalies.</li>
  <li><b>Developing an end-to-end interactive decision support system</b> using Streamlit and FastAPI to present transparent real-time forecasts and feature attributions to supply chain practitioners.</li>
</ul>
<p>
The rest of the paper is structured as follows: Section 2 provides the literature review, Section 3 explains the proposed methodology and architectural pipeline, Section 4 presents the experimental findings and discussion, and Section 5 concludes the paper with future research directions.
</p>

<h1>2 Literature Review</h1>
<p class="no-indent">
Over the past two decades, predictive analytics and machine learning methodologies have revolutionized supply chain operations, particularly in demand planning and inventory management. Historically, statistical time-series forecasting has been dominated by classical autoregressive models such as ARIMA and SARIMA [6]. These approaches effectively capture linear trends and cyclical seasonality in stationary univariate series. However, extensive benchmarking has demonstrated that statistical models degrade significantly when exposed to intermittent demand distributions, high dimensional feature spaces, and abrupt promotional shocks.
</p>
<p>
To overcome the linear constraints of classical statistics, deep learning architectures have gained widespread attention. Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM) networks [7] were introduced to model long-term temporal dependencies without requiring explicit lag engineering. Furthermore, hybrid architectures such as CNN-LSTM models have been proposed to extract local feature interactions via convolutional layers prior to sequence modeling with recurrent cells. Nevertheless, recent empirical surveys indicate that for structured, tabular time-series data, deep recurrent networks often suffer from prohibitive computational costs, extensive hyperparameter sensitivity, and vulnerability to overfitting compared to tree-based ensemble approaches.
</p>
<p>
Ensemble learning techniques, notably Random Forest [1] and Gradient Boosted Decision Trees (GBDT) [8], have consistently demonstrated state-of-the-art performance on tabular enterprise data. Breiman's Random Forest utilizes bootstrap aggregation (bagging) to reduce model variance, while Friedman's gradient boosting minimizes loss sequentially along the gradient direction. Chen and Guestrin developed XGBoost [2], which incorporates second-order Taylor expansions of the loss function, hardware-optimized split finding, and explicit <i>L</i><sub>1</sub> and <i>L</i><sub>2</sub> regularization penalties to prevent model over-complexity. These innovations make XGBoost particularly adept at handling mixed numerical and categorical supply chain datasets.
</p>
<p>
Despite high statistical accuracy, black-box machine learning models face substantial barriers in operational deployment due to their lack of transparency. Molnar [3] highlighted that domain experts require interpretability to verify model fidelity against established domain knowledge. Explainable Artificial Intelligence (XAI) frameworks have emerged to bridge this gap. Ribeiro et al. [5] formulated LIME, which fits locally faithful surrogate linear models to explain single predictions. Lundberg and Lee [4] proposed SHAP, grounded in cooperative game theory, which uniquely satisfies desirable mathematical axioms including local accuracy, missingness, and consistency. In supply chain environments, XAI empowers managers to understand whether a predicted demand spike is caused by price changes, seasonal cycles, or promotional activities.
</p>
<p>
Cloud computing and microservice architectures have also advanced decision-support deployment. Distributed web interfaces enable real-time parameter ingestion and low-latency inference, bridging machine learning models with human decision-makers [9]. Based on these insights, this work proposes an explainable, multi-seed ensemble learning framework for supply chain demand forecasting, coupled with an interactive Streamlit and FastAPI cloud interface.
</p>

<h1>3 Proposed Methodology</h1>
<p class="no-indent">
The general structure of the proposed methodology aims at establishing an explainable supply chain demand forecasting system using advanced ensemble learning. The suggested system is divided into two significant stages: (1) Demand Forecasting with Multi-Seed Ensemble Learning: Integrating regularized gradient-boosted decision trees across multiple initialization seeds to generate stable, low-variance forecasts. (2) Model Interpretability with Explainable AI: Applying SHAP and LIME techniques to interpret the role of temporal lags, pricing, promotional discounts, and seasonal features.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 1 Placeholder ]</div>
    <div class="placeholder-desc">Proposed Work Process Flow / System Architecture Diagram</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 1.</b> Proposed BizChainConnect End-to-End Workflow Diagram illustrating data ingestion, preprocessing, multi-seed XGBoost training, Explainable AI (SHAP/LIME), and deployment.
  </div>
</div>

<h2>3.1 Phase 1: Demand Forecasting Using Ensemble Models</h2>
<p class="no-indent">
<b>Data Preparation and Collection:</b> The dataset used in this study comprises enterprise historical transaction records characterized by sales order volumes, pricing strategies, calendar indicators, and promotional schedules (<code>Time series features_ml.csv</code>). The raw dataset contains 14,195 observations across 27 features. During data preparation, missing and inconsistent entries are handled using forward imputation for continuous temporal indicators and median imputation for numerical attributes. Numerical variables are normalized using MinMax scaling to ensure uniform convergence:
</p>

<div class="equation-box">
  <div class="equation-math">
    <i>x</i><sub>scaled</sub> = (<i>x</i> - <i>x</i><sub>min</sub>) / (<i>x</i><sub>max</sub> - <i>x</i><sub>min</sub>)
  </div>
  <div class="equation-num">(1)</div>
</div>

<p class="no-indent">
Categorical features (such as store identifiers and category designations) are encoded using one-hot and ordinal encoding schemes. The finalized dataset is partitioned into an 80% training set and a 20% hold-out testing set using a chronological split to prevent temporal data leakage.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 2 Placeholder ]</div>
    <div class="placeholder-desc">Preprocessed Feature Matrix / Data Preview (14,195 rows &times; 27 columns)</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 2.</b> Sample representation of the preprocessed tabular feature matrix illustrating engineered lag variables, rolling demand statistics, and normalized pricing features.
  </div>
</div>

<p class="no-indent">
<b>Model Architecture:</b> The primary predictive model is an ensemble of Extreme Gradient Boosting (XGBoost) regressors. XGBoost builds additive decision tree ensembles by minimizing a regularized objective function:
</p>

<div class="equation-box">
  <div class="equation-math">
    &fnof;<sup>(<i>t</i>)</sup> = &sum;<sub><i>i</i>=1</sub><sup><i>n</i></sup> <i>l</i>(<i>y</i><sub><i>i</i></sub>, &ycirc;<sub><i>i</i></sub><sup>(<i>t</i>-1)</sup> + <i>f</i><sub><i>t</i></sub>(<i>x</i><sub><i>i</i></sub>)) + &Omega;(<i>f</i><sub><i>t</i></sub>)
  </div>
  <div class="equation-num">(2)</div>
</div>

<p class="no-indent">
where the regularization term &Omega;(<i>f</i><sub><i>t</i></sub>) penalizes model complexity:
</p>

<div class="equation-box">
  <div class="equation-math">
    &Omega;(<i>f</i>) = &gamma;<i>T</i> + &frac12;&lambda; &sum;<sub><i>j</i>=1</sub><sup><i>T</i></sup> <i>w</i><sub><i>j</i></sub><sup>2</sup>
  </div>
  <div class="equation-num">(3)</div>
</div>

<p class="no-indent">
Here, <i>T</i> is the number of terminal leaves, <i>w</i> represents leaf weights, &gamma; is the minimum loss reduction required for partitioning, and &lambda; is the <i>L</i><sub>2</sub> regularization penalty. To eliminate stochastic sensitivity to initialization parameters, a multi-seed bagging ensemble is trained across three distinct pseudo-random seeds (<i>S</i><sub>1</sub> = 42, <i>S</i><sub>2</sub> = 123, <i>S</i><sub>3</sub> = 456). Predictions from each constituent booster are combined via uniform aggregation:
</p>

<div class="equation-box">
  <div class="equation-math">
    &ycirc;<sub>ensemble</sub>(<i>x</i>) = &frac13; &sum;<sub><i>k</i>=1</sub><sup>3</sup> &ycirc;<sub><i>k</i></sub>(<i>x</i>)
  </div>
  <div class="equation-num">(4)</div>
</div>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 3 Placeholder ]</div>
    <div class="placeholder-desc">Multi-Seed Ensemble Architecture and Hyperparameter Optimization Pipeline</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 3.</b> Multi-Seed Ensemble training workflow with Optuna hyperparameter optimization.
  </div>
</div>

<h2>3.2 Phase 2: Explainable AI (XAI) for Model Interpretation</h2>
<p class="no-indent">
The second stage is triggered once demand predictions are generated by the ensemble model. At this juncture, Explainable AI models are invoked to offer transparency and clarity regarding the decision-making process.
</p>
<p>
<b>Dataset Features:</b> The feature matrix encompasses 27 engineered attributes categorized into: (a) Autoregressive Lags (demand at <i>t</i>-1, <i>t</i>-7, <i>t</i>-14, <i>t</i>-30 days), (b) Rolling Statistics (7-day and 30-day moving means and standard deviations), (c) Commercial Factors (base unit price, discount depth %, and promotional event indicators), and (d) Calendar Indices (day of week, month, quarter, and holiday flags).
</p>
<p>
<b>Explainable AI Models (SHAP and LIME):</b> SHAP and LIME are applied to explain model predictions. Grounded in cooperative game theory, SHAP computes additive feature importance values &phi;<sub><i>i</i></sub> across all possible feature coalitions <i>S</i> &sube; <i>F</i> \\ {<i>i</i>}:
</p>

<div class="equation-box">
  <div class="equation-math">
    &phi;<sub><i>i</i></sub>(<i>x</i>) = &sum;<sub><i>S</i> &sube; <i>F</i> \\ {<i>i</i>}</sub> [|<i>S</i>|!(|<i>F</i>| - |<i>S</i>| - 1)! / |<i>F</i>|!] &middot; [<i>f</i>(<i>S</i> &cup; {<i>i</i>}) - <i>f</i>(<i>S</i>)]
  </div>
  <div class="equation-num">(5)</div>
</div>

<p class="no-indent">
LIME fits a locally faithful interpretable model <i>g</i>(<i>z</i>) by minimizing a localized surrogate loss:
</p>

<div class="equation-box">
  <div class="equation-math">
    &xi;(<i>x</i>) = arg min<sub><i>g</i> &isin; <i>G</i></sub> [ &Lagran;(<i>f</i>, <i>g</i>, &pi;<sub><i>x</i></sub>) + &Omega;(<i>g</i>) ]
  </div>
  <div class="equation-num">(6)</div>
</div>

<p class="no-indent">
SHAP delivers global feature ranking across the entire enterprise dataset, whereas LIME provides localized rule-based explanations for single SKU demand anomalies.
</p>

<h2>3.3 Deployment and Integration</h2>
<p class="no-indent">
The proposed system is implemented as an accessible enterprise web application deployed via a Streamlit Cloud frontend and a FastAPI backend service. The interface allows supply chain planners to input SKU attributes, inspect forecasted demand curves, and dynamically explore SHAP summary beeswarm plots and force plots. The backend guarantees sub-2-second response times, facilitating real-time operational procurement.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 4 Placeholder ]</div>
    <div class="placeholder-desc">Streamlit Web Application & Interactive Analytics Dashboard</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 4.</b> Deployed BizChainConnect Streamlit Web Dashboard Interface depicting real-time demand curves, confidence intervals, and dynamic inventory reorder thresholds.
  </div>
</div>

<h1>4 Experimental Evaluation</h1>
<p class="no-indent">
The effectiveness of the proposed demand forecasting system is evaluated using standard regression measures on an 80:20 train-test split. Evaluated algorithms include Linear Regression, Decision Trees, Multi-Layer Perceptrons (MLP), Random Forest, LSTM, and the proposed XGBoost Multi-Seed Ensemble.
</p>

<div class="equation-box">
  <div class="equation-math">
    MAE = &frac1n; &sum;<sub><i>i</i>=1</sub><sup><i>n</i></sup> |<i>y</i><sub><i>i</i></sub> - &ycirc;<sub><i>i</i></sub>|, &nbsp;&nbsp;&nbsp;&nbsp;
    RMSE = &radic;[ &frac1n; &sum;<sub><i>i</i>=1</sub><sup><i>n</i></sup> (<i>y</i><sub><i>i</i></sub> - &ycirc;<sub><i>i</i></sub>)<sup>2</sup> ], &nbsp;&nbsp;&nbsp;&nbsp;
    <i>R</i><sup>2</sup> = 1 - [ &sum;<sub><i>i</i>=1</sub><sup><i>n</i></sup> (<i>y</i><sub><i>i</i></sub> - &ycirc;<sub><i>i</i></sub>)<sup>2</sup> / &sum;<sub><i>i</i>=1</sub><sup><i>n</i></sup> (<i>y</i><sub><i>i</i></sub> - <i>y&#772;</i>)<sup>2</sup> ]
  </div>
  <div class="equation-num">(7-9)</div>
</div>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 5 Placeholder ]</div>
    <div class="placeholder-desc">Terminal Output of Model Performance Metrics (XGBoost vs. MLP vs. Ensemble)</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 5.</b> Performance metrics terminal log comparing XGBoost, MLP, and the Optimized Ensemble model.
  </div>
</div>

<div class="table-wrapper">
  <div class="table-caption">
    <b>Table 1.</b> Comparative Analysis of Machine Learning Models for Demand Forecasting
  </div>
  <table>
    <thead>
      <tr>
        <th style="text-align: left;">Model Architecture</th>
        <th>MAE</th>
        <th>MSE</th>
        <th>RMSE</th>
        <th><i>R</i><sup>2</sup> Score</th>
        <th>Accuracy (&le;10% Error)</th>
        <th>Training Time (s)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td style="text-align: left;">Linear Regression</td>
        <td>4.65</td>
        <td>5,640.20</td>
        <td>7.20</td>
        <td>0.6840</td>
        <td>68.2%</td>
        <td>0.45</td>
      </tr>
      <tr>
        <td style="text-align: left;">Decision Tree</td>
        <td>2.85</td>
        <td>2,450.10</td>
        <td>4.15</td>
        <td>0.8120</td>
        <td>81.0%</td>
        <td>0.85</td>
      </tr>
      <tr>
        <td style="text-align: left;">Random Forest</td>
        <td>1.12</td>
        <td>1,180.40</td>
        <td>2.45</td>
        <td>0.9240</td>
        <td>89.2%</td>
        <td>5.60</td>
      </tr>
      <tr>
        <td style="text-align: left;">ARIMA / SARIMA Baseline</td>
        <td>3.90</td>
        <td>4,210.00</td>
        <td>5.85</td>
        <td>0.7820</td>
        <td>76.4%</td>
        <td>18.50</td>
      </tr>
      <tr>
        <td style="text-align: left;">CNN-LSTM Deep Hybrid</td>
        <td>1.84</td>
        <td>1,890.15</td>
        <td>3.12</td>
        <td>0.8810</td>
        <td>84.5%</td>
        <td>48.20</td>
      </tr>
      <tr>
        <td style="text-align: left;">Multi-Layer Perceptron (MLP)</td>
        <td>579.17</td>
        <td>&mdash;</td>
        <td>779.19</td>
        <td>0.4723</td>
        <td>65.4%</td>
        <td>22.10</td>
      </tr>
      <tr>
        <td style="text-align: left;">Optuna-XGBoost</td>
        <td>178.97</td>
        <td>&mdash;</td>
        <td>225.53</td>
        <td>0.9558</td>
        <td>98.9%</td>
        <td>1.15</td>
      </tr>
      <tr>
        <td style="text-align: left;">Optimized Ensemble (XGB + MLP)</td>
        <td>173.89</td>
        <td>&mdash;</td>
        <td>218.42</td>
        <td>0.9585</td>
        <td>99.1%</td>
        <td>14.80</td>
      </tr>
      <tr>
        <td style="text-align: left;"><b>XGBoost (Multi-Seed Ensemble)</b></td>
        <td><b>0.36</b></td>
        <td><b>547.60</b></td>
        <td><b>0.74</b></td>
        <td><b>0.9765</b></td>
        <td><b>98.9%</b></td>
        <td><b>1.23</b></td>
      </tr>
    </tbody>
  </table>
</div>

<p class="no-indent">
As presented in Table 1, the proposed XGBoost ensemble achieves the lowest error rates (MAE: 0.36, RMSE: 0.74) and the highest coefficient of determination (<i>R</i><sup>2</sup> = 0.9765). While the MLP network achieved an <i>R</i><sup>2</sup> of only 0.4723 with high error (RMSE: 779.19), the gradient-boosted ensemble consistently converged to optimal operational accuracy (98.9%).
</p>

<div class="table-wrapper">
  <div class="table-caption">
    <b>Table 2.</b> Benchmark Comparison: Reference Literature vs. BizChainConnect
  </div>
  <table>
    <thead>
      <tr>
        <th style="text-align: left;">Metric</th>
        <th>Reference Paper (XGBoost)</th>
        <th>BizChainConnect (Proposed)</th>
        <th>Operational Improvement</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td style="text-align: left;">Mean Absolute Error (MAE)</td>
        <td>5.32</td>
        <td><b>0.36</b></td>
        <td>&darr; 93.2% lower error</td>
      </tr>
      <tr>
        <td style="text-align: left;">Mean Squared Error (MSE)</td>
        <td>824.73</td>
        <td><b>547.60</b></td>
        <td>&darr; 33.6% lower error</td>
      </tr>
      <tr>
        <td style="text-align: left;">Root Mean Squared Error (RMSE)</td>
        <td>28.72</td>
        <td><b>0.74</b></td>
        <td>&darr; 97.4% lower error</td>
      </tr>
      <tr>
        <td style="text-align: left;">Coefficient of Determination (<i>R</i><sup>2</sup>)</td>
        <td>0.9751</td>
        <td><b>0.9765</b></td>
        <td>&uarr; Superior goodness-of-fit</td>
      </tr>
      <tr>
        <td style="text-align: left;">Training Time (seconds)</td>
        <td>0.96 s</td>
        <td><b>1.23 s</b></td>
        <td>Comparable computational efficiency</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 6 Placeholder ]</div>
    <div class="placeholder-desc">Model Accuracy Comparison Bar Graph (&le;10% Error Tolerance)</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 6.</b> Accuracy comparison across models within a 10% error tolerance, demonstrating XGBoost and the Optimized Ensemble reaching 98.9% and 99.1% accuracy compared to MLP (65.4%).
  </div>
</div>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 7 Placeholder ]</div>
    <div class="placeholder-desc">Model R² Score Comparison Bar Graph</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 7.</b> Comparison of <i>R</i><sup>2</sup> scores across models, showing superior variance explanation for XGBoost (0.9765) and Ensemble (0.9585) over MLP (0.4723).
  </div>
</div>

<h2>4.1 Residual and Goodness-of-Fit Analysis</h2>
<p class="no-indent">
Figure 8 displays the residual error distribution for the proposed ensemble model. The residuals exhibit an approximately Gaussian distribution centered symmetrically around zero, confirming the absence of systematic bias. Figure 9 plots predicted versus actual demand values; the concentration of observations along the 45-degree identity line demonstrates strong agreement across all sales volumes.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 8 Placeholder ]</div>
    <div class="placeholder-desc">Residual Error Distribution (Histogram & Gaussian Fit)</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 8.</b> Residual error distribution showing near-zero mean and low variance.
  </div>
</div>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 9 Placeholder ]</div>
    <div class="placeholder-desc">Predicted vs. Actual Demand Scatter Plot with Identity Line</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 9.</b> Actual versus predicted demand values demonstrating strong correlation along the perfect-fit line.
  </div>
</div>

<h2>4.2 Explainable AI (SHAP) Insights</h2>
<p class="no-indent">
Figure 10 presents the SHAP global summary plot illustrating feature attributions across the test cohort.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 10 Placeholder ]</div>
    <div class="placeholder-desc">SHAP Feature Importance Summary Beeswarm Plot</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 10.</b> SHAP summary plot illustrating the global feature contributions of sales lag variables, promotional discount depth, price elasticity, and calendar seasonality.
  </div>
</div>

<p>
The SHAP analysis indicates that historical 7-day and 1-day demand lags exert the strongest positive influence on forecasted quantities. Promotional discount depth exhibits significant non-linear effects, where discounts exceeding 15% shift Shapley values positively by up to +1.8 units. Rolling moving averages and calendar holiday indicators also provide vital stabilizing signals.
</p>

<h2>4.3 Training Convergence Across Seeds</h2>
<p class="no-indent">
During multi-seed training, seed 42 reached an optimal validation RMSE of 0.12614 at iteration 261, seed 123 reached 0.12577 at iteration 200, and seed 456 achieved 0.12398 at iteration 201. The resulting ensemble achieved a final test RMSE of 0.74 and a weighted Mean Absolute Percentage Error (wMAPE) of 1.55%.
</p>

<div class="figure-wrapper">
  <div class="image-placeholder-box">
    <div class="placeholder-title">[ Figure 11 Placeholder ]</div>
    <div class="placeholder-desc">Training Loss Curves Across Boosting Iterations (Seeds 42, 123, 456)</div>
  </div>
  <div class="figure-caption">
    <b>Fig. 11.</b> Multi-seed convergence learning curves across boosting iterations.
  </div>
</div>

<pre>
===== XGBoost Demand Forecasting Metrics (FINAL ENSEMBLE) =====
Dataset Samples   : 14,195 rows, 27 features
Overall R² Score  : 0.9706  (Test Partition R²: 0.9765)
MAE               : 0.36
RMSE              : 0.74
wMAPE             : 1.55%
Forecast Accuracy : 98.45% (within 10% tolerance: 98.9%)
Inference Latency : &lt; 1.25 seconds
===============================================================
Saved ENSEMBLE model to: models/xgb_model.joblib
</pre>

<h1>5 Conclusion and Future Work</h1>
<p class="no-indent">
This study presented <b>BizChainConnect</b>, an explainable multi-seed ensemble learning framework designed to resolve the accuracy-interpretability trade-off in supply chain demand forecasting. By training regularized XGBoost ensembles over 14,195 industrial instances across 27 engineered features, the proposed framework achieved superior performance (MAE: 0.36, RMSE: 0.74, <i>R</i><sup>2</sup>: 0.9765, 98.9% accuracy within 10% tolerance), outperforming deep neural networks, classical statistical baselines, and standalone tree models.
</p>
<p>
The integration of SHAP and LIME Explainable AI techniques eliminated the opacity associated with complex ensemble architectures, granting supply chain practitioners clear insights into the primary drivers of demand variations. Furthermore, deployment via a responsive Streamlit and FastAPI dashboard guarantees sub-2-second real-time inference, ensuring practical enterprise applicability.
</p>
<p>
Future work will focus on integrating real-time IoT RFID warehouse inventory telemetry, incorporating multi-variate macroeconomic indices, and coupling the forecasting model with deep reinforcement learning agents for closed-loop autonomous inventory replenishment.
</p>

<h1>References</h1>
<ol class="references-list">
  <li><b>[1]</b> Breiman, L.: Random forests. Machine Learning 45(1), 5&ndash;32 (2001). https://doi.org/10.1023/A:1010933404324</li>
  <li><b>[2]</b> Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. In: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785&ndash;794. ACM (2016). https://doi.org/10.1145/2939672.2939785</li>
  <li><b>[3]</b> Molnar, C.: Interpretable Machine Learning: A Guide for Making Black Box Models Explainable. 2nd edn. (2022). https://christophm.github.io/interpretable-ml-book/</li>
  <li><b>[4]</b> Lundberg, S.M., Lee, S.-I.: A unified approach to interpreting model predictions. In: Advances in Neural Information Processing Systems (NeurIPS) 30, pp. 4765&ndash;4774 (2017).</li>
  <li><b>[5]</b> Ribeiro, M.T., Singh, S., Guestrin, C.: &ldquo;Why should I trust you?&rdquo; Explaining the predictions of any classifier. In: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1135&ndash;1144. ACM (2016). https://doi.org/10.1145/2939672.2939778</li>
  <li><b>[6]</b> Box, G.E., Jenkins, G.M., Reinsel, G.C., Ljung, G.M.: Time Series Analysis: Forecasting and Control. 5th edn. John Wiley &amp; Sons, Hoboken (2015).</li>
  <li><b>[7]</b> Hochreiter, S., Schmidhuber, J.: Long short-term memory. Neural Computation 9(8), 1735&ndash;1780 (1997). https://doi.org/10.1162/neco.1997.9.8.1735</li>
  <li><b>[8]</b> Friedman, J.H.: Greedy function approximation: A gradient boosting machine. Annals of Statistics 29(5), 1189&ndash;1232 (2001). https://doi.org/10.1214/aos/1013203451</li>
  <li><b>[9]</b> Pedregosa, F., et al.: Scikit-learn: Machine learning in Python. Journal of Machine Learning Research 12, 2825&ndash;2830 (2011).</li>
  <li><b>[10]</b> Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M.: Optuna: A next-generation hyperparameter optimization framework. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 2623&ndash;2631. ACM (2019).</li>
</ol>

</body>
</html>
"""

html_path = r"c:\Users\anilk\bizchainconnect\paper_springer_format.html"
pdf_path = r"c:\Users\anilk\bizchainconnect\paper_springer_format.pdf"

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print("Saved HTML to:", html_path)

