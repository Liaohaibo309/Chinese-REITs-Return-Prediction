# =============================================================================
# SHAP分析代码 - 图4: 特征重要性对比
# =============================================================================

# 加载必要的包
library(fastshap)
library(ggplot2)
library(dplyr)
library(reshape2)
library(patchwork)

# 设置随机种子保证可重复性
set.seed(1234)

# 选择用于SHAP分析的模型
selected_models <- list(
  "Elastic Net" = enet_model,
  "LightGBM" = lgb_model,
  "Ensemble_Wt" = NULL  # 集成模型需要特殊处理
)

# 准备SHAP分析数据
# 从训练数据中抽样以减少计算时间（可选）
sample_size <- min(500, nrow(x_train))  # 使用500个样本或全部样本
shap_sample_indices <- sample(1:nrow(x_train), sample_size)
x_shap <- x_train[shap_sample_indices, ]
y_shap <- y_train[shap_sample_indices]

# 创建特征名称映射（将技术性特征名转换为可读名称）
feature_mapping <- data.frame(
  original = colnames(x_train),
  readable = colnames(x_train)  # 这里可以添加更友好的名称
)

# =============================================================================
# 1. 为Elastic Net计算SHAP值
# =============================================================================
cat("Calculating SHAP values for Elastic Net...\n")

# 为Elastic Net创建预测函数
pred_fun_elastic <- function(object, newdata) {
  as.numeric(predict(object, newx = as.matrix(newdata), s = "lambda.min"))
}

# 计算SHAP值
shap_elastic <- fastshap::explain(
  selected_models[["Elastic Net"]],
  X = as.data.frame(x_shap),
  pred_wrapper = pred_fun_elastic,
  nsim = 50  # 减少模拟次数以加快计算
)

# =============================================================================
# 2. 为LightGBM计算SHAP值
# =============================================================================
cat("Calculating SHAP values for LightGBM...\n")

# 为LightGBM创建预测函数
pred_fun_lightgbm <- function(object, newdata) {
  as.numeric(predict(object, as.matrix(newdata)))
}

# 计算SHAP值
shap_lightgbm <- fastshap::explain(
  selected_models[["LightGBM"]],
  X = as.data.frame(x_shap),
  pred_wrapper = pred_fun_lightgbm,
  nsim = 50
)

# =============================================================================
# 3. 为加权集成模型计算SHAP值（近似方法）
# =============================================================================
cat("Calculating SHAP values for Weighted Ensemble...\n")
# =============================================================================
# 3. 为加权集成模型计算SHAP值的替代方法
# =============================================================================
cat("Calculating SHAP values for Weighted Ensemble (Alternative Method)...\n")

#直接计算各模型的SHAP值然后加权平均
calculate_weighted_shap <- function() {
  # 计算各基础模型的SHAP值
  shap_xgb <- fastshap::explain(
    xgb_native,
    X = as.data.frame(x_shap),
    pred_wrapper = function(object, newdata) {
      as.numeric(predict(object, newdata = xgb.DMatrix(as.matrix(newdata)), 
                         iteration_range = c(1, best_iteration)))
    },
    nsim = 20
  )
  
  shap_lgb <- fastshap::explain(
    lgb_model,
    X = as.data.frame(x_shap),
    pred_wrapper = function(object, newdata) {
      as.numeric(predict(object, as.matrix(newdata)))
    },
    nsim = 20
  )
  
  shap_rf <- fastshap::explain(
    rf_model,
    X = as.data.frame(x_shap),
    pred_wrapper = function(object, newdata) {
      as.numeric(predict(object, newdata = as.data.frame(newdata)))
    },
    nsim = 20
  )
  
  shap_nn <- fastshap::explain(
    nn_model,
    X = as.data.frame(x_shap),
    pred_wrapper = function(object, newdata) {
      as.numeric(predict(object, as.matrix(newdata)))
    },
    nsim = 20
  )
  
  # CatBoost的SHAP计算需要特殊处理
  pred_fun_catboost <- function(object, newdata) {
    pool <- catboost.load_pool(
      data = as.matrix(newdata),
      cat_features = which(colnames(newdata) %in% categorical_vars)
    )
    as.numeric(catboost.predict(catboost_model, pool))
  }
  
  shap_catboost <- fastshap::explain(
    catboost_model,
    X = as.data.frame(x_shap),
    pred_wrapper = pred_fun_catboost,
    nsim = 20
  )
  
  # 加权平均SHAP值
  weights <- c(XGB = 0.25, LightGBM = 0.25, CatBoost = 0.25, RF = 0.15, NN = 0.10)
  shap_weighted <- (as.matrix(shap_xgb) * weights["XGB"] +
                      as.matrix(shap_lgb) * weights["LightGBM"] +
                      as.matrix(shap_catboost) * weights["CatBoost"] +
                      as.matrix(shap_rf) * weights["RF"] +
                      as.matrix(shap_nn) * weights["NN"]) / sum(weights)
  
  return(shap_weighted)
}

# 计算加权SHAP值
shap_ensemble <- calculate_weighted_shap()


# =============================================================================
# 4. 计算平均绝对SHAP值并准备绘图数据
# =============================================================================
cat("Preparing data for visualization...\n")

# 计算每个特征的平均绝对SHAP值
calculate_mean_abs_shap <- function(shap_values) {
  if (is.matrix(shap_values)) {
    return(colMeans(abs(shap_values)))
  } else {
    return(colMeans(abs(as.matrix(shap_values))))
  }
}

mean_shap_elastic <- calculate_mean_abs_shap(shap_elastic)
mean_shap_lightgbm <- calculate_mean_abs_shap(shap_lightgbm)
mean_shap_ensemble <- calculate_mean_abs_shap(shap_ensemble)

# 创建数据框
shap_importance <- data.frame(
  feature = names(mean_shap_elastic),
  Elastic_Net = mean_shap_elastic,
  LightGBM = mean_shap_lightgbm,
  Ensemble_Wt = mean_shap_ensemble,
  stringsAsFactors = FALSE
)

# 重塑数据为长格式
shap_long <- reshape2::melt(
  shap_importance,
  id.vars = "feature",
  variable.name = "model",
  value.name = "mean_abs_shap"
)

# 选择前15个最重要的特征（按三个模型的平均重要性）
top_features <- shap_importance %>%
  mutate(avg_importance = (Elastic_Net + LightGBM + Ensemble_Wt) / 3) %>%
  arrange(desc(avg_importance)) %>%
  head(15) %>%
  pull(feature)

shap_long_filtered <- shap_long %>% 
  filter(feature %in% top_features)

# =============================================================================
# 5. 创建图4：特征重要性对比
# =============================================================================
cat("Creating Figure 4: Feature Importance Comparison...\n")
figure4_enhanced <- ggplot(shap_long_filtered, 
                           aes(x = reorder(feature, mean_abs_shap), 
                               y = mean_abs_shap, 
                               fill = model)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), 
           width = 0.7, alpha = 0.9) +
  scale_fill_manual(
    values = c("Elastic_Net" = "#1f77b4", 
               "LightGBM" = "#ff7f0e", 
               "Ensemble_Wt" = "#2ca02c"),
    labels = c("Elastic Net", "LightGBM", "Weighted Ensemble"),
    name = "Model Type"
  ) +
  coord_flip() +
  labs(
    title = "Fig 4. Feature Importance Comparison Across Prediction Models",
    subtitle = "Based on mean absolute SHAP values for REITs returns prediction",
    x = NULL,
    y = "Mean |SHAP| Value",
    caption = "Note: SHAP values quantify feature contribution to model predictions. Higher values indicate greater importance."
  ) +
  theme_minimal() +
  theme(
    text = element_text(family = "Times New Roman", color = "black"),
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 10, hjust = 0.5),
    plot.caption = element_text(size = 8, hjust = 0, face = "italic"),
    axis.title.x = element_text(size = 10, face = "bold"),
    axis.title.y = element_text(size = 10, face = "bold"),
    axis.text = element_text(size = 9, color = "black"),
    legend.title = element_text(face = "bold", size = 9),
    legend.text = element_text(size = 9),
    legend.position = "bottom",
    panel.grid.major = element_line(color = "grey85", linewidth = 0.3),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank()
  ) +
 
  scale_y_continuous(expand = expansion(mult = c(0, 0.15)))
# 显示图形
print(figure4_enhanced)

# 保存图形
ggsave("Fig4.tif", figure4_enhanced, 
       width = 10, height = 8, dpi = 600)
cat("Figure 4 saved as 'Fig4.tif'\n")

# =============================================================================
# 6. 输出关键发现摘要
# =============================================================================
cat("\n=== SHAP ANALYSIS SUMMARY ===\n")

# 找出每个模型中最重要的特征
top_by_model <- shap_long_filtered %>%
  group_by(model) %>%
  slice_max(order_by = mean_abs_shap, n = 3) %>%
  arrange(model, desc(mean_abs_shap))

cat("Top 3 features by model:\n")
for (m in unique(top_by_model$model)) {
  cat("\n", m, ":\n")
  model_features <- top_by_model %>% filter(model == m)
  for (i in 1:nrow(model_features)) {
    cat("  ", i, ". ", model_features$feature[i], 
        " (SHAP = ", round(model_features$mean_abs_shap[i], 5), ")\n", sep = "")
  }
}

# 找出在三个模型中都很重要的共同特征
common_important <- shap_long_filtered %>%
  group_by(feature) %>%
  summarise(
    avg_shap = mean(mean_abs_shap),
    rank_consistency = sd(mean_abs_shap) / avg_shap  # 越低表示一致性越高
  ) %>%
  arrange(desc(avg_shap)) %>%
  head(5)

cat("\nMost consistently important features across all models:\n")
for (i in 1:nrow(common_important)) {
  cat("  ", i, ". ", common_important$feature[i], 
      " (Avg SHAP = ", round(common_important$avg_shap[i], 5), 
      ", Consistency = ", round(common_important$rank_consistency[i], 3), ")\n", sep = "")
}

# =============================================================================
# 7. 保存SHAP数据供后续分析使用
# =============================================================================
shap_results <- list(
  shap_values = list(
    elastic_net = shap_elastic,
    lightgbm = shap_lightgbm,
    ensemble = shap_ensemble
  ),
  importance_data = shap_importance,
  sample_data = list(
    x = x_shap,
    y = y_shap,
    features = colnames(x_shap)
  )
)

saveRDS(shap_results, "SHAP_analysis_results.rds")
cat("SHAP results saved as 'SHAP_analysis_results.rds'\n")

cat("\n=== SHAP分析完成 ===\n")
