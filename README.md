Short-Term Household Electricity Demand Forecasting

1.Introduction
Household electricity consumption varies throughout the day as a result of appliance usage, resident behaviors, and daily routines, making short-term demand forecasting a challenging task. Previous research has explored advanced techniques for improving load forecasting (Zhang et al., 2025) and estimating energy usage (Niu et al., 2025). Given this backdrop, the present study assesses conventional benchmarks, statistical methodologies, machine learning, and foundational models to ascertain their prediction accuracy and practical utility for estimating residential electricity consumption over a 24-hour timeframe.
2.Dataset and preprocessing
The UCI Individual Household Electric Power Consumption dataset (UCI, n.d.) comprises 2,075,259 minute-by-minute records collected from 16 December 2006 to 26 November 2010. Timestamp validation disclosed no inconsistencies or duplications, although seven evaluated parameters displayed 25,979 missing data points (1.252%). The total data completeness was recorded at 98.748%. The selected forecasting aim was global_active_power (kW). Hourly aggregation pertains to the utilization of electrical metrics and coverage-modified sums for sub-metering parameters. Incomplete boundary hours were excluded, whereas coverage below 80% prompted causal reconstruction with historical seasonal data and increasing medians. The resulting dataset consisted of 34,587 hourly observations, including 437 reconstructed target values (1.263%). The evaluation of forecasts was exclusively based on actual objectives to guaranty reliability and prevent inaccurate assessments.
3.Exploratory data analysis
Figure 1: Long-Term Electricity Demand and Variability


Figure 2: Daily and Weekly Electricity Consumption Patterns
An extensive examination of 33,749 total training hours uncovers significant discrepancies in household energy consumption, presenting an average of 1.090 kW, a median of 0.798 kW, and a standard deviation of 0.897 kW. A peak consumption of 6.561 kW and a positive skewness of 1.301 suggest infrequent instances of markedly elevated demand. MSTL decomposition reveals that daily seasonality (0.3875) is the predominant factor, succeeded by trend (0.2068) and weekly seasonality (0.1487), hence underscoring the necessity for seasonal modeling. Present intensity demonstrates the most robust link with active power (0.999), succeeded by reactive power (0.313) and voltage (-0.376). However, these simultaneous connections do not inherently lead to enhanced predictive accuracy when utilizing previous data.
4.Stationarity and evaluation design
Stationarity was evaluated with the ADF and KPSS tests at a significance threshold of 0.05. The initial demand series yielded contradictory outcomes, as ADF dismissed the unit-root hypothesis while KPSS refuted level stationarity. The most straightforward alteration recommended by both evaluations was first-order differencing. Second-order differencing augmented variance, indicating that more standard differencing could introduce superfluous variability. Seasonal differencing was analyzed to address persistent consumption trends. The initial demand series was preserved for state-space modeling, enabling the chosen model specification to manage differencing internally.

Transformation	ADF Statistic	ADF p-value	KPSS Statistic	KPSS p-value	Variance
Original	-13.2491	8.850e-25	1.2974	0.0100	0.8034
First difference	-44.6860	0.000e+00	0.0194	0.1000	0.4596
Second difference	-57.0974	0.000e+00	0.0070	0.1000	0.9817
Daily difference	-41.3002	0.000e+00	0.0091	0.1000	0.9030
Weekly difference	-20.1161	0.000e+00	0.0424	0.1000	0.8570
First + daily difference	-42.4164	0.000e+00	0.0383	0.1000	0.7385
Table 1: Stationarity Test Results for Differencing Transformations

Figure 4: ACF and PACF Before and After Differencing
4.1Forecasting protocol
The chronological evaluation encompassed 34,251 hours of instruction (from December 16, 2006, 18:00:00 to November 12, 2010, 20:00:00) and 336 hours of meticulously supervised examination (from November 12, 2010, 21:00:00 to November 26, 2010, 20:00:00). Fourteen unique 24-hour forecasts were generated using progressively available historical data, thus preventing future information leakage. Statistical metrics and LightGBM weights remained stable throughout the testing phase, with seed 42 guaranteeing reproducibility. The assessment of predictive efficacy was performed with MAE, MSE, RMSE, sMAPE, and MASE. The model rankings were affected by RMSE because of its sensitivity to substantial forecasting errors. MASE quantified standardized absolute errors relative to the training seasonal-naive baseline, while sMAPE assessed relative variations. Consistently monitored subjects enabled fair and dependable evaluations of diverse forecasting techniques.
4.2Benchmark performance
The benchmark models set a standard for performance by utilizing historical averages (Mean), the latest observation (naïve), repeating daily and weekly demand trends (24-hour and 168-hour seasonal naïve), and linear trend projections (Drift). The Weekly Seasonal Naive method attains the lowest benchmark RMSE of 0.8275 kW, marginally exceeding the Mean of 0.8297 kW. Notwithstanding the more apparent daily seasonal patterns observed in history, weekly consumption trends offer improved forecast accuracy throughout evaluation. In contrast, Naive and Drift have minimal efficacy in capturing variations in hourly demand (Table 3, Figure 7).
5.Statistical modelling and exogenous variables
SARIMA incorporates lag dependence through autoregressive and moving-average elements, in addition to both regular and seasonal differencing. A recently established 90-day fitting period reduces computational costs. The extensive non-seasonal analysis assesses all 147 combinations of p=0–6, d=0–2, and q=0–6; 115 converge well. The ARIMA(4, 1, 5) model produces an AIC of 3458.752. The leading five convergent orders are evaluated across eight daily seasonal setups (P, D, Q = 0 or 1; period 24); 31 of 40 exhibit convergence. The selected SARIMA(4, 1, 3)(1, 1, 1, 24) demonstrates an AIC of 3157.152. This curated choice does not provide a universal seasonal standard. The model undergoes calibration once, with its state updated after each completed horizon.


Figure 5: SARIMA Residual Distribution, Normality and Autocorrelation

The Ljung-Box statistics for delays of 24, 48, and 168 are 43.593, 55.340, and 172.968, respectively, with associated p-values of 1.273e-04, 4.325e-02, and 2.123e-01. The first two do not reject autocorrelation at 0.05, signifying ongoing daily dependence. The RMSE of SARIMA is 0.6494 kW, indicating a 21.5260% improvement compared to the benchmark, with an empirical coverage of 94.0476% for its nominal 95% prediction interval.
5.1SARIMAX feature benefit
SARIMAX preserves the same statistical sequence and fitting intervals, integrating 24-hour-lagged Global_reactive_power, Voltage, and Global_intensity, as well as cyclic hour and weekday encodings alongside a weekend marker. Training-specific standardization inhibits data leakage. The RMSE reduces to 0.6484 kW, indicating a 21.6404% reduction in comparison to the Weekly Seasonal Naive, although a rise of just +0.15% in relation to SARIMA. The MAE improves from 0.4729 to 0.4661 kW. The combined external influences provide negligible additional impact beyond the seasonal trends. 


Figure 6: SARIMAX Forecast Comparison and Exogenous Feature Contribution

SARIMAX suggests a warning concerning the convergence of maximum likelihood; hence, its marginal advantage is tentative. Evaluations of SARIMA residuals are inadequate for ascertaining the adequacy of SARIMAX residuals. The SARIMAX model attains a coverage of 93.75% for a nominal 95% confidence interval, requiring 417.50 seconds to execute, whereas SARIMA completes the task in 145.5612 seconds. The marginal improvement does not justify the extra fitting cost in the recorded run.
6.Feature-based regression and foundation forecasting
6.1LightGBM and feature ablation
LightGBM discerns nonlinear relationships in power consumption patterns through gradient-boosted decision trees. This execution use conventional regression, as opposed to the transfer-learning approach suggested by Dalal et al. (2025). Predictors include demand lags at 24, 25, 48, 72, 168, and 336-hour periods, along with rolling data, calendar attributes, and variables documented with a 24-hour delay. These traits enable prompt predictions without the need for successive forecasts. Three hyperparameter configurations undergo sequential validation with early stopping, selecting 31 leaves, a depth of 6, and 279 iterations, yielding a validation RMSE of 0.7595. Four cumulative feature configurations preserve identical hyperparameters and training datasets, facilitating a controlled assessment of incremental predictive contributions without independent optimization.

Configuration	MAE	RMSE	RMSE Reduction (%)	Runtime (s)
V1 – Lags	0.4635	0.6301	N/A	2.9683
V2 – Rolling	0.4697	0.6396	-1.4993	4.4042
V3 – Calendar	0.4470	0.6204	2.9979	4.0695
V4 – Measured	0.4647	0.6320	-1.8706	1.4696
Table 2: LightGBM Feature Configuration and Performance Comparison


Figure 7: LightGBM Feature Ablation and 24-Hour Forecast Comparison
The integration of rolling characteristics reduces precision by 1.4993%; calendar factors improve it by 2.9979%; whereas measurable factors lower it by 1.8706%. Calendar data represents the most advantageous additional category in this trial. Lagged evaluated characteristics may be extraneous concerning historical demand, especially regarding magnitude. Importance assessments evaluate model reliance, rather than causal or external legitimacy. 
V3 achieves the lowest retrospective RMSE of 0.6204, while V4, with an RMSE of 0.6320, remains the preferred primary model, avoiding post-hoc selection.
6.2TimesFM foundation model
The pretrained TimesFM model is utilized for zero-shot forecasting without any household-specific weight training. Historical contexts are duplicated before batch inference, and all 14 are verified. The designated timeframe is 1,024 hours; the retained modification depends on prior model initialization. Zhou et al. (2026) examine TimesFM through few-shot residual adaptation for solar energy generation, which differs from the existing zero-shot residential demand issue. Assessing this pretrained approach in comparison to locally modified models evaluates the effectiveness of transferred temporal representations.
7.Comparative accuracy and forecasting behaviour

Model	Rank	MAE	MSE	RMSE	sMAPE (%)	MASE	RMSE Gain (%)
TimesFM	1	0.1847	0.0615	0.2479	19.7885	0.2896	70.0380
LightGBM	2	0.4647	0.3994	0.6320	41.8493	0.7288	23.6275
SARIMAX	3	0.4661	0.4205	0.6484	43.8442	0.7310	21.6404
SARIMA	4	0.4729	0.4217	0.6494	44.8821	0.7416	21.5260
Weekly Seasonal Naive	5	0.5690	0.6848	0.8275	46.7779	0.8924	0.0000
Mean	6	0.6684	0.6884	0.8297	62.2452	1.0483	-0.2657
Daily Seasonal Naive	7	0.5765	0.8016	0.8953	48.7376	0.9041	-8.1929
Drift	8	1.1404	1.8126	1.3463	79.2003	1.7885	-62.6981
Naive	9	1.1406	1.8131	1.3465	79.2023	1.7888	-62.7201
Table 3: Comparative Forecasting Performance Across All Models

Figure 8: Comparative 24-Hour Forecasts Against Observed Electricity Demand
TimesFM has exceptional efficacy across all parameters: RMSE at 0.2479 kW, MAE at 0.1847 kW, MSE at 0.0615, sMAPE at 19.7885%, and MASE at 0.2896. The RMSE demonstrates a 70.0380% boost compared to the most robust benchmark, with increases of +61.82% over SARIMA, +61.76% over SARIMAX, and +60.77% over LightGBM. The expected foundation estimate aligns more precisely with the documented variations and the evening peak than the more intricate options. Naive and Drift models exhibit minimal variation and overlook periods of less demand; seasonal benchmarks fail to consider changes in peak periods and intensity.


Figure 9: Forecast Error Distribution and Systematic Bias Across Models
The loading time for TimesFM is 15.82 seconds, while the inference duration is 15.53 seconds. The significant improvement in accuracy necessitates additional testing; the timings encompass various procedures and do not confirm hardware-agnostic speed superiority.
8.Critical discussion and final recommendation
8.1Forecast-origin information
Calendar variables are established in advance; demand delays, cumulative summaries, and measurable covariates can be derived from completed historical data. A 24-hour shift ensures that the final forecasting stage employs a measurement preceding its origin. Acknowledged that forthcoming reactive power, voltage, and intensity are excluded. Utilizing those parameters would yield conditional predictions rather than operational ones, unless they are available independently in advance. This is particularly important as current intensity is almost perfectly correlated with demand. Validation of historical context may not guaranty safeguarding against all possible leaks, including overlaps arising from foundation-model pretraining.
8.2Practical recommendation
TimesFM serves as the precise suggestion for this residence and assessment timeframe. The empirical coverage stands at 88.39% for nominal 80% prediction intervals, but SARIMA reaches 94.0476% and SARIMAX obtains 93.75% for theoretical 95% intervals. The nominal values vary, hence coverage alone cannot determine enhanced calibration or interval efficacy. TimesFM exhibits reduced transparency and necessitates appropriate pretrained weights; LightGBM provides localized training, clear feature assessment, and little documented fitting expenses. The Weekly Seasonal Naive model serves as a comprehensible alternative. SARIMA clarifies seasonal patterns and lengths, although it retains residual correlation; the convergence warning and minor improvement of SARIMAX diminish its practicality.
8.3Limitations, future work and reproducibility
TimesFM is the exact recommendation for this dwelling and evaluation period. Subsequent research should encompass diverse homes, lengthy evaluation periods, and seasonal variations through protracted rolling-origin validation. Further improvements might include the comparison of prediction intervals at uniform confidence levels, assessing computational efficiency across various hardware systems, and using real-time weather and occupancy projections available at the moment of prediction. Disparities in model training durations may influence comparative effectiveness, requiring further investigation in regulated settings. Computational validation yielded 24 successful verifications out of 24, supported by 15 exported analysis cells, 118 archived documents, dependency records, and a reusable pipeline. Notwithstanding the confirmation of archive integrity, autonomous end-to-end execution remains crucial for attaining total reproducibility. All recorded results maintain their original numerical precision.
References
Dalal, S., Lilhore, U.K., Seth, B., Radulescu, M. and Hamrioui, S. (2025) ‘A hybrid model for short-term energy load prediction based on transfer learning with LightGBM for smart grids in smart energy systems’, Journal of Urban Technology, 32(1), pp. 49–75. https://doi.org/10.1080/10630732.2024.2380639.
Niu, H., Du, P., Xie, H., Li, C., Liu, Z. and Shi, Y. (2025) ‘Research on a coupled forecasting model for monthly electricity sales based on electricity consumption forecasting and line loss analysis’, 2025 5th International Conference on New Energy and Power Engineering (ICNEPE), Guangzhou, China, pp. 216–222. https://doi.org/10.1109/ICNEPE67923.2025.11384236.
Zhang, C., Yu, Y., Zhang, T., Song, K., Wang, Y. and Gao, S. (2025) ‘Short-term load forecasting based on graph convolution and dendritic deep learning’, IEEE Transactions on Network Science and Engineering, 12(4), pp. 3221–3233. https://doi.org/10.1109/TNSE.2025.3558193.
Zhou, P., Cai, F., Jiang, W., Deng, X., Wu, Y., Wu, W. and Ruan, J. (2026) ‘TimesFM-based photovoltaic power forecasting with few-shot residual adaptation under data scarcity’, Energies, 19(21), article 5210. 
https://doi.org/10.3390/en19215210.
