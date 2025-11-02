# =============================================================================
# 图5: 关键特征的SHAP依赖图
# =============================================================================

# =============================================================================

# 加载必要的包
library(ggplot2)
library(dplyr)
library(patchwork)

# 从保存的文件中加载SHAP分析结果
shap_results <- readRDS("SHAP_analysis_results.rds")

# 提取数据
shap_elastic <- shap_results$shap_values$elastic_net
shap_lightgbm <- shap_results$shap_values$lightgbm
shap_ensemble <- shap_results$shap_values$ensemble
x_shap <- shap_results$sample_data$x
y_shap <- shap_results$sample_data$y
feature_names <- shap_results$sample_data$features

# 转换为数据框格式
x_shap_df <- as.data.frame(x_shap)
colnames(x_shap_df) <- feature_names

# 计算每个特征的平均绝对SHAP值（跨所有模型）
mean_abs_shap_all <- colMeans(abs(shap_elastic) + abs(shap_lightgbm) + abs(shap_ensemble)) / 3

# 选择前3个最重要的特征
top_features <- names(sort(mean_abs_shap_all, decreasing = TRUE))[1:3]
cat("Selected top features for dependency plots:\n")
print(top_features)

# 创建SHAP依赖图函数
create_shap_dependency_plot <- function(feature_name, shap_values, feature_data, model_name) {
  
  # 创建数据框
  plot_data <- data.frame(
    feature_value = feature_data[[feature_name]],
    shap_value = shap_values[[feature_name]]
  )
  
  # 计算相关性
  correlation <- cor(plot_data$feature_value, plot_data$shap_value, use = "complete.obs")
  
  # 创建散点图与平滑曲线
  p <- ggplot(plot_data, aes(x = feature_value, y = shap_value)) +
    geom_point(alpha = 0.4, size = 1, color = "steelblue") +
    geom_smooth(method = "loess", color = "red", se = TRUE, fill = "pink", alpha = 0.3) +
    labs(
      title = feature_name,
      subtitle = paste(model_name, "| Corr:", round(correlation, 3)),
      x = feature_name,
      y = "SHAP Value"
    ) +
    theme_minimal() +
    theme(
      text = element_text(family = "Times New Roman"),
      plot.title = element_text(size = 10, face = "bold", hjust = 0.5),
      plot.subtitle = element_text(size = 9, hjust = 0.5),
      axis.title = element_text(size = 9),
      axis.text = element_text(size = 8),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
      panel.grid.minor = element_blank()
    )
  
  return(p)
}

# =============================================================================
# 创建图5: 关键特征的SHAP依赖图组合
# =============================================================================

# =============================================================================
# 修复图5: 关键特征的SHAP依赖图（修复特征名称问题）
# =============================================================================

# 检查SHAP值矩阵的结构
cat("Checking SHAP matrices structure...\n")
cat("shap_elastic dimensions:", dim(shap_elastic), "\n")
cat("shap_lightgbm dimensions:", dim(shap_lightgbm), "\n")
cat("shap_ensemble dimensions:", dim(shap_ensemble), "\n")

# 检查特征名称
cat("Top features:", top_features, "\n")
cat("shap_elastic column names:", if(!is.null(colnames(shap_elastic))) colnames(shap_elastic)[1:5] else "No column names", "\n")
cat("x_shap_df column names:", colnames(x_shap_df)[1:5], "\n")

# 如果SHAP矩阵没有列名，我们需要手动设置
if(is.null(colnames(shap_elastic))) {
  cat("Setting column names for SHAP matrices...\n")
  colnames(shap_elastic) <- colnames(x_shap_df)
  colnames(shap_lightgbm) <- colnames(x_shap_df)
  colnames(shap_ensemble) <- colnames(x_shap_df)
}

# 确保所有特征都在SHAP矩阵中
available_features <- intersect(top_features, colnames(shap_elastic))
cat("Available features in SHAP matrices:", length(available_features), "of", length(top_features), "\n")

if(length(available_features) < length(top_features)) {
  missing_features <- setdiff(top_features, colnames(shap_elastic))
  cat("Missing features:", missing_features, "\n")
  # 使用可用的特征
  top_features <- available_features
}

# 重新创建SHAP依赖图函数（修复版本）
create_shap_dependency_plot_fixed <- function(feature_name, shap_matrix, feature_data, model_name) {
  
  # 确保特征存在于SHAP矩阵中
  if(!feature_name %in% colnames(shap_matrix)) {
    stop(paste("Feature", feature_name, "not found in SHAP matrix for", model_name))
  }
  
  # 创建数据框
  plot_data <- data.frame(
    feature_value = feature_data[[feature_name]],
    shap_value = shap_matrix[, feature_name]
  )
  
  # 计算相关性
  correlation <- cor(plot_data$feature_value, plot_data$shap_value, use = "complete.obs")
  
  # 创建散点图与平滑曲线
  p <- ggplot(plot_data, aes(x = feature_value, y = shap_value)) +
    geom_point(alpha = 0.4, size = 1, color = "steelblue") +
    geom_smooth(method = "loess", color = "red", se = TRUE, fill = "pink", alpha = 0.3) +
    labs(
      title = feature_name,
      subtitle = paste(model_name, "| Corr:", round(correlation, 3)),
      x = feature_name,
      y = "SHAP Value"
    ) +
    theme_minimal() +
    theme(
      text = element_text(family = "Times New Roman"),
      plot.title = element_text(size = 10, face = "bold", hjust = 0.5),
      plot.subtitle = element_text(size = 9, hjust = 0.5),
      axis.title = element_text(size = 9),
      axis.text = element_text(size = 8),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
      panel.grid.minor = element_blank()
    )
  
  return(p)
}

# 重新创建图5
cat("Creating Figure 5: SHAP Dependency Plots for Key Features...\n")

all_plots <- list()
plot_counter <- 1
model_names <- c("Elastic Net", "LightGBM", "Weighted Ensemble")
shap_list <- list(shap_elastic, shap_lightgbm, shap_ensemble)

for (feature in top_features) {
  for (i in 1:length(model_names)) {
    tryCatch({
      p <- create_shap_dependency_plot_fixed(
        feature_name = feature,
        shap_matrix = shap_list[[i]],
        feature_data = x_shap_df,
        model_name = model_names[i]
      )
      all_plots[[plot_counter]] <- p
      plot_counter <- plot_counter + 1
    }, error = function(e) {
      cat("Error creating plot for", feature, "in", model_names[i], ":", e$message, "\n")
    })
  }
}

# 检查是否成功创建了任何图形
if(length(all_plots) == 0) {
  cat("No plots were created. Attempting alternative approach...\n")
  
  # 备选方法：直接使用矩阵索引而不是列名
  all_plots <- list()
  plot_counter <- 1
  
  for (feature_idx in 1:length(top_features)) {
    feature <- top_features[feature_idx]
    
    # 在特征数据中找到特征的列索引
    feature_col_idx <- which(colnames(x_shap_df) == feature)
    
    if(length(feature_col_idx) == 0) {
      cat("Feature", feature, "not found in x_shap_df\n")
      next
    }
    
    for (i in 1:length(model_names)) {
      # 直接使用列索引
      plot_data <- data.frame(
        feature_value = x_shap_df[, feature_col_idx],
        shap_value = shap_list[[i]][, feature_col_idx]
      )
      
      # 计算相关性
      correlation <- cor(plot_data$feature_value, plot_data$shap_value, use = "complete.obs")
      
      # 创建散点图与平滑曲线
      p <- ggplot(plot_data, aes(x = feature_value, y = shap_value)) +
        geom_point(alpha = 0.4, size = 1, color = "steelblue") +
        geom_smooth(method = "loess", color = "red", se = TRUE, fill = "pink", alpha = 0.3) +
        labs(
          title = feature,
          subtitle = paste(model_names[i], "| Corr:", round(correlation, 3)),
          x = feature,
          y = "SHAP Value"
        ) +
        theme_minimal() +
        theme(
          text = element_text(family = "Times New Roman"),
          plot.title = element_text(size = 10, face = "bold", hjust = 0.5),
          plot.subtitle = element_text(size = 9, hjust = 0.5),
          axis.title = element_text(size = 9),
          axis.text = element_text(size = 8),
          panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
          panel.grid.minor = element_blank()
        )
      
      all_plots[[plot_counter]] <- p
      plot_counter <- plot_counter + 1
    }
  }
}

# 如果仍然没有图形，尝试更简单的方法
if(length(all_plots) == 0) {
  cat("Still no plots created. Using simplest approach...\n")
  
  # 使用前6个特征（按索引）
  all_plots <- list()
  plot_counter <- 1
  
  for (feature_idx in 1:min(6, ncol(x_shap_df))) {
    feature <- colnames(x_shap_df)[feature_idx]
    
    for (i in 1:length(model_names)) {
      # 直接使用列索引
      plot_data <- data.frame(
        feature_value = x_shap_df[, feature_idx],
        shap_value = shap_list[[i]][, feature_idx]
      )
      
      # 计算相关性
      correlation <- cor(plot_data$feature_value, plot_data$shap_value, use = "complete.obs")
      
      # 创建散点图与平滑曲线
      p <- ggplot(plot_data, aes(x = feature_value, y = shap_value)) +
        geom_point(alpha = 0.4, size = 1, color = "steelblue") +
        geom_smooth(method = "loess", color = "red", se = TRUE, fill = "pink", alpha = 0.3) +
        labs(
          title = feature,
          subtitle = paste(model_names[i], "| Corr:", round(correlation, 3)),
          x = feature,
          y = "SHAP Value"
        ) +
        theme_minimal() +
        theme(
          text = element_text(family = "Times New Roman"),
          plot.title = element_text(size = 10, face = "bold", hjust = 0.5),
          plot.subtitle = element_text(size = 9, hjust = 0.5),
          axis.title = element_text(size = 9),
          axis.text = element_text(size = 8),
          panel.grid.major = element_line(color = "grey90", linewidth = 0.2),
          panel.grid.minor = element_blank()
        )
      
      all_plots[[plot_counter]] <- p
      plot_counter <- plot_counter + 1
    }
  }
}

# 使用patchwork创建组合图
if(length(all_plots) > 0) {
  # 计算行数和列数
  n_features <- length(unique(sapply(all_plots, function(p) p$labels$title)))
  n_models <- length(model_names)
  
  figure5 <- wrap_plots(all_plots, ncol = n_models, nrow = n_features) +
    plot_annotation(
      title = "Fig 5. SHAP Dependency Plots for Key Features Across Models",
    
      caption = "Corr = Pearson correlation coefficient between the feature value and SHAP value (positive values indicate positive correlation with predicted returns).",
      theme = theme(
        plot.title = element_text(
          family = "Times New Roman", 
          size = 14, 
          face = "bold", 
          hjust = 0.5
        ),
        # 【关键修改2：设置图注格式，符合PLOS规范】
        plot.caption = element_text(
          family = "Times New Roman",  # 与正文字体一致
          size = 8,  # 图注字号小于标题，符合学术图表惯例
          hjust = 0,  # 左对齐（
          margin = margin(t = 10)  # 图注与图表主体间距10pt，避免拥挤
        )
      )
    )
  
  # 显示图形
  print(figure5)
  
  # 保存图形（保持TIFF格式，符合PLOS要求）
  ggsave(
    filename = "Fig5.tif",
    plot = figure5,
    width = 16,
    height = 10,
    dpi = 600
  )
  cat("Saved: Fig5.tif\n")
} else {
  cat("ERROR: Could not create any plots. Please check the data structure.\n")
}
