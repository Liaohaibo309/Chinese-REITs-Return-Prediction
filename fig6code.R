# =============================================================================
# 图6: 11个模型间SHAP值相关性热图（包含两个集成模型）
# =============================================================================

# 加载必要的包
library(ggplot2)
library(reshape2)
library(patchwork)
library(fastshap)

# 设置随机种子保证可重复性
set.seed(1234)

# 定义11个模型名称（9个基础模型 + 2个集成模型）
all_model_names <- c(
  "OLS", "Ridge", "Elastic Net", "Random Forest", "SVM", 
  "XGBoost", "LightGBM", "CatBoost", "Neural Network",
  "Ensemble_Wt", "Ensemble_Stack"
)

# 对应的模型对象列表
all_models <- list(
  ols_model, ridge_model, enet_model, rf_model, svm_model,
  xgb_native, lgb_model, catboost_model, nn_model,
  NULL, NULL  # 集成模型没有单一对象，需要特殊处理
)

# 确保所有模型对象都存在（除了集成模型）
models_exist <- sapply(all_models[1:9], function(x) !is.null(x))
if(!all(models_exist)) {
  missing_models <- all_model_names[1:9][!models_exist]
  warning(paste("以下模型对象不存在:", paste(missing_models, collapse = ", ")))
  all_model_names <- all_model_names[c(models_exist, TRUE, TRUE)]  # 保留集成模型
  all_models <- all_models[c(models_exist, TRUE, TRUE)]
}

cat("将计算以下模型的SHAP值:", paste(all_model_names, collapse = ", "), "\n")

# =============================================================================
# 准备SHAP分析数据
# =============================================================================

# 使用与之前相同的训练数据
if(!exists("x_train") || !exists("y_train")) {
  stop("训练数据x_train和y_train不存在，请确保已经运行了模型训练代码")
}

# 从训练数据中抽样以减少计算时间
sample_size <- min(500, nrow(x_train))
shap_sample_indices <- sample(1:nrow(x_train), sample_size)
x_shap <- x_train[shap_sample_indices, ]
y_shap <- y_train[shap_sample_indices]

cat("SHAP分析样本量:", sample_size, "\n")
cat("特征数量:", ncol(x_shap), "\n")

# =============================================================================
# 为每个模型创建预测函数（包括集成模型）
# =============================================================================

create_prediction_function <- function(model_name, model_obj) {
  switch(model_name,
         "OLS" = function(object, newdata) {
           as.numeric(predict(object, newdata = as.data.frame(newdata)))
         },
         "Ridge" = function(object, newdata) {
           as.numeric(predict(object, newx = as.matrix(newdata), s = "lambda.min"))
         },
         "Elastic Net" = function(object, newdata) {
           as.numeric(predict(object, newx = as.matrix(newdata), s = "lambda.min"))
         },
         "Random Forest" = function(object, newdata) {
           as.numeric(predict(object, newdata = as.data.frame(newdata)))
         },
         "SVM" = function(object, newdata) {
           as.numeric(predict(object, newdata = as.data.frame(newdata)))
         },
         "XGBoost" = function(object, newdata) {
           as.numeric(predict(object, newdata = xgb.DMatrix(as.matrix(newdata)), 
                              iterationrange = c(1, best_iteration)))
         },
         "LightGBM" = function(object, newdata) {
           as.numeric(predict(object, as.matrix(newdata)))
         },
         "CatBoost" = function(object, newdata) {
           pool <- catboost.load_pool(
             data = as.matrix(newdata),
             cat_features = which(colnames(newdata) %in% categorical_vars)
           )
           as.numeric(catboost.predict(object, pool))
         },
         "Neural Network" = function(object, newdata) {
           as.numeric(predict(object, as.matrix(newdata)))
         },
         "Ensemble_Wt" = function(object, newdata) {
           # 加权集成模型的预测函数
           weights <- c(XGB = 0.25, LightGBM = 0.25, CatBoost = 0.25, RF = 0.15, NN = 0.10)
           
           # 获取各基础模型的预测
           xgb_pred <- predict(xgb_native, newdata = xgb.DMatrix(as.matrix(newdata)), 
                               iterationrange = c(1, best_iteration))
           lgb_pred <- predict(lgb_model, as.matrix(newdata))
           
           catboost_test <- catboost.load_pool(
             data = as.matrix(newdata),
             cat_features = which(colnames(newdata) %in% categorical_vars)
           )
           catboost_pred <- catboost.predict(catboost_model, catboost_test)
           
           rf_pred <- predict(rf_model, newdata = as.data.frame(newdata))
           nn_pred <- predict(nn_model, as.matrix(newdata))
           
           # 加权平均
           ensemble_pred <- (xgb_pred * weights["XGB"] +
                               lgb_pred * weights["LightGBM"] +
                               catboost_pred * weights["CatBoost"] +
                               rf_pred * weights["RF"] +
                               nn_pred * weights["NN"]) / sum(weights)
           
           return(as.numeric(ensemble_pred))
         },
         "Ensemble_Stack" = function(object, newdata) {
           # Stacking集成模型的预测函数
           stack_test <- data.frame(
             ols_pred = as.numeric(predict(ols_model, newdata = as.data.frame(newdata))),
             ridge_pred = as.numeric(predict(ridge_model, newx = as.matrix(newdata), s = "lambda.min")),
             enet_pred = as.numeric(predict(enet_model, newx = as.matrix(newdata), s = "lambda.min")),
             rf_pred = as.numeric(predict(rf_model, newdata = as.data.frame(newdata))),
             xgb_pred = as.numeric(predict(xgb_native, newdata = xgb.DMatrix(as.matrix(newdata)), 
                                           iterationrange = c(1, best_iteration))),
             lgb_pred = as.numeric(predict(lgb_model, as.matrix(newdata))),
             nn_pred = as.numeric(predict(nn_model, as.matrix(newdata))),
             catboost_pred = {
               pool <- catboost.load_pool(
                 data = as.matrix(newdata),
                 cat_features = which(colnames(newdata) %in% categorical_vars)
               )
               as.numeric(catboost.predict(catboost_model, pool))
             }
           )
           
           # 处理缺失值
           stack_test[is.na(stack_test)] <- 0
           
           # 生成Stacking预测
           ensemble_pred <- predict(meta_model, newdata = stack_test)
           return(as.numeric(ensemble_pred))
         }
  )
}

# =============================================================================
# 计算所有模型的SHAP值
# =============================================================================

cat("Calculating SHAP values for all models...\n")

shap_values_list <- list()

# 如果已有单个模型的SHAP结果，直接加载
if(file.exists("All_Models_SHAP_Results.rds")) {
  existing_results <- readRDS("All_Models_SHAP_Results.rds")
  cat("Loaded existing SHAP results for individual models\n")
  
  # 添加已计算的单个模型SHAP值
  for(model_name in all_model_names[1:9]) {
    if(model_name %in% names(existing_results$shap_values)) {
      shap_values_list[[model_name]] <- existing_results$shap_values[[model_name]]
      cat(sprintf("  Using existing SHAP for %s\n", model_name))
    }
  }
}

# 计算缺失的模型SHAP值（包括集成模型）
for(i in 1:length(all_model_names)) {
  model_name <- all_model_names[i]
  
  # 如果已经存在，跳过
  if(model_name %in% names(shap_values_list)) {
    next
  }
  
  model_obj <- all_models[[i]]
  
  cat(sprintf("Calculating SHAP for %s...\n", model_name))
  
  tryCatch({
    # 为每个模型创建预测函数
    pred_fun <- create_prediction_function(model_name, model_obj)
    
    # 对于集成模型，使用虚拟对象
    if(model_name %in% c("Ensemble_Wt", "Ensemble_Stack")) {
      explain_obj <- list(name = model_name)  # 虚拟对象
    } else {
      explain_obj <- model_obj
    }
    
    # 计算SHAP值
    shap_values <- fastshap::explain(
      explain_obj,
      X = as.data.frame(x_shap),
      pred_wrapper = pred_fun,
      nsim = 30  # 减少模拟次数以加快计算
    )
    
    shap_values_list[[model_name]] <- shap_values
    cat(sprintf("  Successfully calculated SHAP for %s\n", model_name))
    
  }, error = function(e) {
    cat(sprintf("  Error calculating SHAP for %s: %s\n", model_name, e$message))
  })
}

# 检查是否成功计算了足够的模型SHAP值
if(length(shap_values_list) < 2) {
  stop("未能计算足够模型的SHAP值，无法进行相关性分析")
}

cat(sprintf("Successfully calculated SHAP values for %d out of %d models\n", 
            length(shap_values_list), length(all_model_names)))

# 保存完整的SHAP结果
shap_results_all <- list(
  shap_values = shap_values_list,
  sample_data = list(x = x_shap, y = y_shap, features = colnames(x_shap)),
  analysis_date = Sys.Date()
)

saveRDS(shap_results_all, "All_Models_SHAP_Results_With_Ensemble.rds")
cat("All models SHAP results (with ensemble) saved as 'All_Models_SHAP_Results_With_Ensemble.rds'\n")

# =============================================================================
# 计算模型间SHAP值相关性
# =============================================================================

# 增强的安全相关性计算函数
safe_cor <- function(x, y) {
  # 检查是否有足够的非缺失值
  complete_cases <- complete.cases(x, y)
  if(sum(complete_cases) < 2) return(NA)
  
  x_clean <- x[complete_cases]
  y_clean <- y[complete_cases]
  
  # 检查标准差是否为零
  if(sd(x_clean) == 0 || sd(y_clean) == 0) return(NA)
  
  # 计算相关性
  tryCatch({
    return(cor(x_clean, y_clean))
  }, error = function(e) {
    return(NA)
  })
}

# 计算模型间的SHAP值相关性矩阵
calculate_model_correlations <- function(shap_values_list) {
  n_models <- length(shap_values_list)
  model_names <- names(shap_values_list)
  
  # 初始化相关性矩阵
  cor_matrix <- matrix(NA, nrow = n_models, ncol = n_models)
  rownames(cor_matrix) <- model_names
  colnames(cor_matrix) <- model_names
  
  # 计算每对模型之间的相关性
  for (i in 1:n_models) {
    for (j in 1:n_models) {
      if (i <= j) {  # 只计算上三角矩阵，避免重复计算
        model1 <- model_names[i]
        model2 <- model_names[j]
        
        # 计算特征级别的中位数相关性
        n_features <- ncol(shap_values_list[[model1]])
        feature_cors <- numeric(n_features)
        valid_cors <- 0
        
        for (k in 1:n_features) {
          cor_result <- safe_cor(
            shap_values_list[[model1]][, k], 
            shap_values_list[[model2]][, k]
          )
          
          if(!is.na(cor_result)) {
            feature_cors[k] <- cor_result
            valid_cors <- valid_cors + 1
          } else {
            feature_cors[k] <- NA
          }
        }
        
        # 使用有效相关性的中位数
        if(valid_cors > 0) {
          cor_matrix[i, j] <- median(feature_cors, na.rm = TRUE)
          cor_matrix[j, i] <- cor_matrix[i, j]  # 对称矩阵
        } else {
          cor_matrix[i, j] <- NA
          cor_matrix[j, i] <- NA
        }
        
        cat(sprintf("  %s vs %s: %d/%d valid features, correlation = %.3f\n",
                    model1, model2, valid_cors, n_features,
                    cor_matrix[i, j]))
      }
    }
  }
  
  return(cor_matrix)
}

# 计算相关性矩阵
cat("Calculating SHAP value correlations between models...\n")
cor_matrix <- calculate_model_correlations(shap_values_list)

cat("Correlation Matrix:\n")
print(cor_matrix)

# =============================================================================
# 创建图6: 模型间SHAP值相关性热图
# =============================================================================

cat("Creating Fig6: SHAP Value Correlation Heatmap Between Models...\n")

# 重塑数据用于ggplot2
cor_melt <- melt(cor_matrix)
colnames(cor_melt) <- c("Model1", "Model2", "Correlation")

# 创建热图
figure6 <- ggplot(cor_melt, aes(x = Model1, y = Model2, fill = Correlation)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(label = ifelse(is.na(Correlation), "NA", sprintf("%.2f", Correlation))), 
            color = "black", size = 3.5, family = "Times New Roman", fontface = "bold") +
  scale_fill_gradient2(
    low = "blue", 
    mid = "white", 
    high = "red",
    midpoint = 0,
    limits = c(-1, 1),
    name = "Correlation",
    na.value = "grey90"
  ) +
  labs(
    title = "Fig 6. SHAP Value Correlation Heatmap Between REITs Prediction Models",
    subtitle = "Correlation of feature-level SHAP values across machine learning models (including ensembles)",
    x = NULL,
    y = NULL
  ) +
  theme_minimal() +
  theme(
    text = element_text(family = "Times New Roman"),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 11, hjust = 0.5, margin = margin(b = 15)),
    axis.title = element_text(size = 12, face = "bold"),
    axis.text = element_text(size = 9),
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.title = element_text(face = "bold", size = 11),
    legend.text = element_text(size = 10),
    panel.grid = element_blank()
  ) +
  coord_fixed()

# 显示图形
print(figure6)

# 保存图形
ggsave(
  filename = "Figure6_SHAP_Correlation_Heatmap_With_Ensemble.tif",
  plot = figure6,
  width = 12,
  height = 10,
  dpi = 600
)
cat("Saved: Figure6_SHAP_Correlation_Heatmap_With_Ensemble.tif\n")

# =============================================================================
# 创建聚类热图（按相关性聚类模型）
# =============================================================================

cat("Creating clustered heatmap...\n")

# 使用层次聚类重新排序模型
if(!all(is.na(cor_matrix))) {
  # 移除全为NA的行和列
  na_rows <- apply(cor_matrix, 1, function(x) all(is.na(x)))
  na_cols <- apply(cor_matrix, 2, function(x) all(is.na(x)))
  
  if(sum(!na_rows) > 1 && sum(!na_cols) > 1) {
    cor_matrix_clean <- cor_matrix[!na_rows, !na_cols]
    
    # 计算距离矩阵并进行层次聚类
    dist_matrix <- as.dist(1 - cor_matrix_clean)
    hc <- hclust(dist_matrix)
    model_order <- rownames(cor_matrix_clean)[hc$order]
    
    # 按聚类结果重新排序相关性矩阵
    cor_matrix_clustered <- cor_matrix[model_order, model_order]
    
    # 创建聚类热图
    cor_melt_clustered <- melt(cor_matrix_clustered)
    colnames(cor_melt_clustered) <- c("Model1", "Model2", "Correlation")
    
    figure6_clustered <- ggplot(cor_melt_clustered, 
                                aes(x = Model1, y = Model2, fill = Correlation)) +
      geom_tile(color = "white", linewidth = 0.8) +
      geom_text(aes(label = ifelse(is.na(Correlation), "NA", sprintf("%.2f", Correlation))), 
                color = "black", size = 3.5, family = "Times New Roman", fontface = "bold") +
      scale_fill_gradient2(
        low = "blue", 
        mid = "white", 
        high = "red",
        midpoint = 0,
        limits = c(-1, 1),
        name = "Correlation",
        na.value = "grey90"
      ) +
      labs(
        title = "Fig 6. SHAP Value Correlation Heatmap (Clustered)",
        subtitle = "Models clustered by similarity in SHAP value patterns (including ensembles)",
        x = NULL,
        y = NULL
      ) +
      theme_minimal() +
      theme(
        text = element_text(family = "Times New Roman"),
        plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
        plot.subtitle = element_text(size = 11, hjust = 0.5, margin = margin(b = 15)),
        axis.title = element_text(size = 12, face = "bold"),
        axis.text = element_text(size = 9),
        axis.text.x = element_text(angle = 45, hjust = 1),
        legend.title = element_text(face = "bold", size = 11),
        legend.text = element_text(size = 10),
        panel.grid = element_blank()
      ) +
      coord_fixed()
    
    # 保存聚类热图
    ggsave(
      filename = "Fig6.tif",
      plot = figure6_clustered,
      width = 12,
      height = 10,
      dpi = 600
    )
    cat("Saved: Fig6.tif\n")
    
    # 输出聚类信息
    cat("\nModel Clustering Order (from hierarchical clustering):\n")
    for(i in 1:length(model_order)) {
      cat(sprintf("%d. %s\n", i, model_order[i]))
    }
  }
}


