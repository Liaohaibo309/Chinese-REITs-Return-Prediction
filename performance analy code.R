# ##############################################################################
# 模型性能比较：计算MAE、RMSE、R²并可视化
# 适用数据：你之前生成的"final_comparison_results.dta"（含各模型预测值与真实Target）
# ##############################################################################

# ---------------------------
# 1. 加载依赖包与预测结果数据
# ---------------------------
# 安装并加载必需包（若未安装）
if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")
if (!requireNamespace("haven", quietly = TRUE)) install.packages("haven")
if (!requireNamespace("ggplot2", quietly = TRUE)) install.packages("ggplot2")
if (!requireNamespace("Metrics", quietly = TRUE)) install.packages("Metrics")  # 简化指标计算
if (!requireNamespace("reshape2", quietly = TRUE)) install.packages("reshape2") # 数据重塑用于可视化

# 加载包
library(dplyr)
library(haven)
library(ggplot2)
library(Metrics)
library(reshape2)

# 加载你的预测结果数据（关键：确保路径与你保存"final_comparison_results.dta"的路径一致）
pred_results <- read_dta("final_comparison_results.dta")

# ---------------------------
# 2. 数据预处理：筛选测试集+清理无效值
# ---------------------------
# 沿用之前的时间范围（测试集：start_time+1 到 end_time），避免用训练集计算性能
start_time <- 688  # 与你预测代码中的start_time一致
end_time <- 983    # 与你预测代码中的end_time一致
test_data <- pred_results %>%
  filter(Timeofdate >= (start_time + 1) & Timeofdate <= end_time) %>%  # 仅保留测试集
  select(Target, starts_with("Pred_")) %>%  # 仅保留"真实值(Target)"和"所有预测列(Pred_开头)"
  na.omit()  # 删除含NA的行（避免SVM等可能跳过的模型影响整体计算）

# 检查数据有效性
cat("测试集有效样本量：", nrow(test_data), "\n")
cat("参与比较的模型数量：", length(setdiff(colnames(test_data), "Target")), "\n")
cat("模型列表：", paste(setdiff(colnames(test_data), "Target"), collapse = ", "), "\n")

# ---------------------------
# 3. 定义模型列表与指标计算函数
# ---------------------------
# 整理要比较的模型（排除可能的异常列，仅保留预测列）
model_names <- setdiff(colnames(test_data), "Target")
# 给模型列起更简洁的名称（用于后续表格/图表展示，可选但推荐）
model_alias <- list(
  "Pred_OLS" = "OLS",
  "Pred_Ridge" = "Ridge",
  "Pred_ENet" = "Elastic Net",
  "Pred_RF" = "Random Forest",
  "Pred_SVM" = "SVM",
  "Pred_XGB" = "XGBoost",
  "Pred_LightGBM" = "LightGBM",
  "Pred_NN" = "Neural Network",
  "Pred_CatBoost" = "CatBoost",
  "Pred_Ensemble_Wt" = "Weighted Ensemble",
  "Pred_Ensemble_Stack" = "Stacking Ensemble"
)

# 计算单个模型的3个指标（MAE、RMSE、R²）
calculate_metrics <- function(actual, predicted) {
  data.frame(
    MAE = round(mae(actual, predicted), 4),    # 平均绝对误差（越小越好）
    RMSE = round(rmse(actual, predicted), 4),  # 均方根误差（越小越好）
    R2 = round(cor(actual, predicted)^2, 4),   # 决定系数（越大越好，最大值1）
    check.names = FALSE
  )
}

# ---------------------------
# 4. 循环计算所有模型的性能指标
# ---------------------------
# 初始化结果表格
performance_table <- data.frame(Model = character(), MAE = numeric(), RMSE = numeric(), R2 = numeric())

# 逐个模型计算指标并填入表格
for (model_col in model_names) {
  # 获取模型简洁名称（若未定义则用原列名）
  model_label <- ifelse(!is.null(model_alias[[model_col]]), model_alias[[model_col]], model_col)
  
  # 计算指标（捕获可能的错误，如模型无预测值）
  metrics <- tryCatch({
    calculate_metrics(actual = test_data$Target, predicted = test_data[[model_col]])
  }, error = function(e) {
    data.frame(MAE = NA, RMSE = NA, R2 = NA)
  })
  
  # 拼接结果
  performance_table <- rbind(performance_table, data.frame(
    Model = model_label,
    MAE = metrics$MAE,
    RMSE = metrics$RMSE,
    R2 = metrics$R2
  ))
}

# 按"RMSE从小到大"排序（优先展示性能最好的模型）
performance_table <- performance_table %>% arrange(RMSE)

# 打印完整性能表格
cat("\n==================== 各模型性能对比表 ====================\n")
print(performance_table, row.names = FALSE)


# ---------------------------
# 6. 保存结果
# ---------------------------
# 保存性能表格为CSV（方便后续分析/报告）
write.csv(performance_table, "model_performance_comparison.csv", row.names = FALSE, fileEncoding = "UTF-8")

###金融业绩指标评价
# 金融模型评估（仅保留多空组合的核心指标：累积收益率、夏普比率、最大回撤）
# 加载必要评估包（移除可视化相关包，仅保留核心数据处理与指标计算包）
library(PerformanceAnalytics)
library(xts)
library(dplyr)

# 1. 准备评估数据（仅保留核心必要列，确保数据有效性）
results <- subset(dat, Timeofdate %in% test_periods)
# 验证核心列是否存在（多空组合计算需Raw_Return、rf；时间索引需Timeofdate）
if (!all(c("Raw_Return", "rf", "Timeofdate") %in% colnames(results))) {
  stop("数据集中缺少必要列：Raw_Return、rf或Timeofdate")
}

# 2. 模型信息定义（仅保留非基准模型，基准无多空组合；Column为预测列名）
model_info <- data.frame(
  Model = c("OLS", "XGBoost", "LightGBM", "Ridge", "Elastic Net", 
            "Random Forest", "SVM", "Neural Network", "CatBoost",
            "Ensemble_Wt", "Ensemble_Stack"),
  Column = c("Pred_OLS", "Pred_XGB", "Pred_LightGBM", "Pred_Ridge", "Pred_ENet",
             "Pred_RF", "Pred_SVM", "Pred_NN", "Pred_CatBoost",
             "Pred_Ensemble_Wt", "Pred_Ensemble_Stack"),
  stringsAsFactors = FALSE
)

transaction_cost <- 0.001  # 交易成本（单边0.1%，与原代码一致）

# 3. 投资组合构建函数（仅保留Top/Bottom组合构建，为多空组合计算做准备）
build_portfolio <- function(data, prediction_col, top_percent = 0.2, transaction_cost = 0) {
  if (!"Raw_Return" %in% colnames(data)) stop("缺少Raw_Return列（用于计算组合收益）")
  
  portfolio_returns <- data %>%
    group_by(Timeofdate) %>%
    arrange(desc(!!sym(prediction_col))) %>%  # 按预测值降序排序
    mutate(
      rank = row_number(),
      total = n(),
      # 划分Top（前20%）和Bottom（后20%）组合
      portfolio = ifelse(rank <= ceiling(total * top_percent), "Top", 
                         ifelse(rank >= floor(total * (1 - top_percent)), "Bottom", "Middle"))
    ) %>%
    filter(portfolio %in% c("Top", "Bottom")) %>%  # 仅保留Top和Bottom用于多空计算
    group_by(Timeofdate, portfolio) %>%
    summarise(
      # 组合收益 = 原始收益均值 - 单边交易成本（与原代码一致）
      portfolio_return = mean(Raw_Return, na.rm = TRUE) - transaction_cost,
      rf = mean(rf, na.rm = TRUE),  # 保留无风险利率（用于计算夏普比率）
      .groups = "drop"
    ) %>%
    ungroup()
  
  return(portfolio_returns)
}

# 4. 原始收益率极端值处理（与原代码逻辑一致，避免极端值影响）
trim_extreme_returns <- function(data, trim = 0.01) {
  if (!"Raw_Return" %in% colnames(data)) stop("缺少Raw_Return列（用于极端值处理）")
  # 1%分位数缩尾处理
  q <- quantile(data$Raw_Return, probs = c(trim, 1 - trim), na.rm = TRUE)
  data$Raw_Return <- pmax(pmin(data$Raw_Return, q[2]), q[1])
  return(data)
}
results <- trim_extreme_returns(results)  # 执行极端值处理

# 5. 核心指标计算函数（仅保留多空组合需的3个指标，保留原交易成本处理）
## 5.1 累积收益率计算（与原代码一致：每期收益扣交易成本后累乘）
cumulative_return <- function(returns, transaction_cost = 0) {
  net_returns <- returns - transaction_cost  # 扣除交易成本（多空组合需额外扣2倍成本，后续传入）
  cumprod(1 + net_returns) - 1  # 累积收益率公式
}

## 5.2 多空组合核心指标计算（仅返回：累积收益率、夏普比率、最大回撤）
calc_longshort_metrics <- function(longshort_data, transaction_cost = 0) {
  if (nrow(longshort_data) < 2) return(NULL)  # 数据量不足时返回空（避免计算错误）
  
  # 提取多空组合基础数据
  ls_returns <- longshort_data$portfolio_return  # 多空组合收益率（已扣单边成本，后续加扣多空额外成本）
  rf <- longshort_data$rf                      # 无风险利率（用于计算夏普比率）
  # 构建时间序列对象（用于计算最大回撤，依赖PerformanceAnalytics包）
  time_dates <- as.Date("2000-01-01") + (longshort_data$Timeofdate - 1)
  ls_returns_ts <- xts(ls_returns, order.by = time_dates)
  
  # 计算3个核心指标（保留原多空组合交易成本处理：交易成本×2）
  # 1. 累积收益率：多空组合需额外扣除1倍交易成本（总扣2倍，与原代码一致）
  ls_cum_return <- last(cumulative_return(ls_returns, transaction_cost = transaction_cost))
  # 2. 夏普比率：（多空组合超额收益均值）/（多空组合收益标准差）
  excess_returns <- ls_returns - rf  # 超额收益 = 多空收益 - 无风险利率
  ls_sharpe <- ifelse(sd(ls_returns) == 0, 0, mean(excess_returns, na.rm = TRUE) / sd(ls_returns, na.rm = TRUE))
  # 3. 最大回撤：基于时间序列计算峰谷跌幅（与原代码一致）
  ls_max_drawdown <- maxDrawdown(ls_returns_ts)
  
  # 返回仅包含3个核心指标的列表
  list(
    Cumulative_Return = ls_cum_return,
    Sharpe_Ratio = ls_sharpe,
    Max_Drawdown = ls_max_drawdown
  )
}

## 5.3 多空组合构建与指标计算（整合Top/Bottom→多空，保留原交易成本逻辑）
calculate_longshort_performance <- function(portfolio_data, transaction_cost = 0) {
  if (nrow(portfolio_data) == 0) return(NULL)
  
  # 拆分Top和Bottom组合（按时间排序，确保多空收益对应）
  top_port <- filter(portfolio_data, portfolio == "Top") %>% arrange(Timeofdate)
  bottom_port <- filter(portfolio_data, portfolio == "Bottom") %>% arrange(Timeofdate)
  
  # 构建多空组合（Top收益 - Bottom收益，与原代码一致）
  longshort_port <- top_port %>%
    left_join(bottom_port, by = "Timeofdate", suffix = c(".top", ".bottom")) %>%
    mutate(
      # 多空组合收益率 = Top组合收益 - Bottom组合收益（已扣单边成本）
      portfolio_return = portfolio_return.top - portfolio_return.bottom,
      rf = rf.top  # 统一使用Top组合的无风险利率（日频数据无差异）
    ) %>%
    select(Timeofdate, portfolio_return, rf)  # 仅保留多空组合必要列
  
  # 计算多空组合核心指标（传入2倍交易成本，与原代码一致）
  ls_metrics <- calc_longshort_metrics(longshort_port, transaction_cost = transaction_cost * 2)
  
  # 返回多空组合指标与原始收益数据（数据用于后续验证，指标用于汇总）
  list(
    LongShort_Metrics = ls_metrics,
    LongShort_Returns = longshort_port
  )
}

# 6. 批量评估所有模型的多空组合性能
all_ls_performance <- list()  # 存储各模型多空组合结果

for (i in 1:nrow(model_info)) {
  model_name <- model_info$Model[i]
  pred_col <- model_info$Column[i]
  cat("Evaluating Long-Short Portfolio for", model_name, "\n")
  
  # 检查预测列是否存在（避免数据列缺失导致错误）
  if (!pred_col %in% colnames(results)) {
    cat("Warning: Prediction column '", pred_col, "' not found for ", model_name, "\n", sep = "")
    next
  }
  
  # 步骤1：构建Top/Bottom组合（已扣单边交易成本）
  port_data <- build_portfolio(results, pred_col, transaction_cost = transaction_cost)
  # 步骤2：构建多空组合并计算核心指标（扣2倍交易成本，与原代码一致）
  ls_perf <- calculate_longshort_performance(port_data, transaction_cost = transaction_cost)
  
  # 存储当前模型多空组合结果（仅保留有效结果）
  if (!is.null(ls_perf$LongShort_Metrics)) {
    all_ls_performance[[model_name]] <- ls_perf$LongShort_Metrics
  } else {
    cat("Warning: Failed to calculate Long-Short metrics for", model_name, "\n")
  }
}

# 7. 汇总多空组合核心指标结果（整理为数据框，便于输出与保存）
ls_summary_table <- data.frame(
  Model = character(),
  Cumulative_Return = numeric(),
  Sharpe_Ratio = numeric(),
  Max_Drawdown = numeric(),
  stringsAsFactors = FALSE
)

for (model_name in names(all_ls_performance)) {
  metrics <- all_ls_performance[[model_name]]
  # 拼接当前模型多空组合指标到汇总表
  ls_summary_table <- rbind(ls_summary_table, data.frame(
    Model = model_name,
    Cumulative_Return = metrics$Cumulative_Return,
    Sharpe_Ratio = metrics$Sharpe_Ratio,
    Max_Drawdown = metrics$Max_Drawdown,
    stringsAsFactors = FALSE
  ))
}

# 8. 输出与保存结果（按交易成本命名文件，便于区分不同参数结果）
cat("\n===== 多空组合核心指标汇总（交易成本：", transaction_cost*100, "%）=====\n", sep = "")
print(ls_summary_table, row.names = FALSE)

# 保存汇总结果到CSV文件（路径可根据需求修改）
output_filename <- paste0("longshort_core_metrics_transcost_", transaction_cost, ".csv")
write.csv(ls_summary_table, output_filename, row.names = FALSE)
cat("\n多空组合核心指标已保存至：", output_filename, "\n")

cat("\nAll models' Long-Short Portfolio Evaluation Completed!\n")
