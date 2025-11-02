rm(list = ls())
set.seed(1234)  # 全局随机种子

# 加载核心包（替换shap为fastshap）
library(glmnet)        # 正则化回归（Ridge和Elastic Net）
library(randomForest)   # 随机森林
library(e1071)         # SVM
library(xgboost)
library(lightgbm)      # LightGBM
library(catboost)      # 新增CatBoost
library(haven)         # 处理Stata文件
library(caret)         # 特征工程和自动调参
library(keras)         # 神经网络
library(dplyr)         # 数据处理
library(doParallel)    # 并行计算
library(fastDummies)   # 因子变量转哑变量
library(lubridate)     # 处理时间特征
library(tensorflow)
library(fastshap)      # 替换shap：SHAP值计算与可视化
library(reshape2)      # 辅助SHAP可视化数据重塑
library(ggplot2)       # 确保ggplot2加载（可视化依赖）

# 检查并安装依赖（替换shap为fastshap）
if (!requireNamespace("lightgbm", quietly = TRUE)) install.packages("lightgbm")
if (!requireNamespace("catboost", quietly = TRUE)) install.packages("catboost")
if (!requireNamespace("lubridate", quietly = TRUE)) install.packages("lubridate")
if (!requireNamespace("fastshap", quietly = TRUE)) install.packages("fastshap")  # 安装fastshap包
if (!requireNamespace("ggplot2", quietly = TRUE)) install.packages("ggplot2")    # 确保可视化包安装

# 导入数据集
dat <- read_dta("reits8211.dta")

# 分类变量处理
categorical_vars <- c("Typeofproperty", "Typeofasset")  
dat[categorical_vars] <- lapply(dat[categorical_vars], as.factor)

# 增强的缺失值处理函数（不变）
handle_missing <- function(data) {
  num_cols <- sapply(data, is.numeric)
  cat_cols <- sapply(data, is.factor)  # 只保留因子型（排除字符型）
  
  # 数值型用中位数填充
  data[num_cols] <- lapply(data[num_cols], function(x) {
    if(any(is.na(x))) x[is.na(x)] <- median(x, na.rm = TRUE)
    x
  })
  
  # 分类变量用众数填充
  data[cat_cols] <- lapply(data[cat_cols], function(x) {
    if(any(is.na(x))) {
      mode_val <- names(sort(table(x), decreasing = TRUE))[1]
      x[is.na(x)] <- mode_val
    }
    as.factor(x)  # 强制为因子型
  })
  
  # 移除所有字符型列
  char_cols <- sapply(data, is.character)
  if (any(char_cols)) {
    warning(paste("移除以下字符型列（无法用于建模）：", paste(names(char_cols)[char_cols], collapse = ", ")))
    data <- data[, !char_cols, drop = FALSE]
  }
  
  # 处理无穷大值
  data[num_cols] <- lapply(data[num_cols], function(x) {
    if(any(is.infinite(x))) x[is.infinite(x)] <- median(x[!is.infinite(x)], na.rm = TRUE)
    x
  })
  
  return(data)
}

# 应用缺失值处理（不变）
dat <- handle_missing(dat)

# 创建存储预测结果的列（新增OLS预测列，不变）
dat$Pred_OLS <- NA        # 新增：OLS回归（作为基准模型）
dat$Pred_Ridge <- NA       # 岭回归
dat$Pred_ENet <- NA        # 弹性网络
dat$Pred_RF <- NA          # 随机森林
dat$Pred_SVM <- NA         # 支持向量机
dat$Pred_XGB <- NA         # XGBoost
dat$Pred_LightGBM <- NA    # LightGBM
dat$Pred_NN <- NA          # 神经网络
dat$Pred_CatBoost <- NA    # 新增CatBoost
dat$Pred_Ensemble_Wt <- NA # 新增加权集成
dat$Pred_Ensemble_Stack <- NA # 新增Stacking集成

# 设置滚动预测区间（不变）
start_time <- 688
end_time <- 983
test_periods <- (start_time + 1):end_time

# 准备训练数据（不变）
train_indices <- which(dat$Timeofdate >= 1 & dat$Timeofdate <= start_time)
if (length(train_indices) == 0) stop("训练集为空，请检查Timeofdate范围")
df_train <- dat[train_indices, ]
y_train <- df_train$Target  # 目标变量

# 特征列处理（不变）
excluded_cols <- c("FDCD", "Timeofdate", "Target", "Raw_Return", "MR", "rf")
feature_cols <- setdiff(names(df_train), excluded_cols)
# 筛选出数值型特征
all_possible_features <- setdiff(names(df_train), excluded_cols)
numeric_feature_mask <- sapply(df_train[, all_possible_features], is.numeric)
numeric_features <- names(numeric_feature_mask)[numeric_feature_mask]

# 处理分类变量（转为哑变量，确保数值型，不变）
if (length(setdiff(categorical_vars, excluded_cols)) > 0) {
  # 对分类变量进行独热编码
  df_train_dummy <- dummy_cols(df_train[, c(numeric_features, setdiff(categorical_vars, excluded_cols))], 
                               remove_selected_columns = TRUE)
  # 强制所有列转为数值型
  x_train <- as.matrix(df_train_dummy %>% mutate(across(everything(), as.numeric)))
} else {
  x_train <- as.matrix(df_train[, numeric_features] %>% mutate(across(everything(), as.numeric)))
}

# 移除常数特征（不变）
constant_cols <- apply(x_train, 2, function(x) length(unique(x)) == 1)
x_train <- x_train[, !constant_cols, drop = FALSE]
non_constant_features <- colnames(x_train)

# 打印训练数据信息（不变）
cat("训练数据信息：\n")
cat("- 样本量：", nrow(x_train), "行\n")
cat("- 特征数：", ncol(x_train), "列\n")
cat("- 移除的常数特征数：", sum(constant_cols), "\n")
cat("- 特征数据类型：", paste(unique(sapply(x_train, class)), collapse = ","), "\n")  # 应全为numeric

# 最终缺失值处理（不变）
x_train[is.na(x_train)] <- 0
y_train[is.na(y_train)] <- median(y_train, na.rm = TRUE)
train_df <- data.frame(x_train, Target = y_train)

# 为CatBoost准备数据（保留因子变量，不变）
catboost_train <- catboost.load_pool(
  data = x_train,
  label = y_train,
  cat_features = which(colnames(x_train) %in% categorical_vars)
)

# 初始化并行计算（不变）
cl <- makeCluster(detectCores() - 1)
registerDoParallel(cl)
fitControl <- trainControl(method = "cv", number = 5, allowParallel = TRUE)

# ---------------------------
# 1. 线性回归模型（新增OLS + 原有正则化模型，不变）
# ---------------------------
# 1.1 OLS回归（无正则化，作为基准模型）
cat("Training OLS regression...\n")
ols_model <- lm(Target ~ ., data = train_df)  # 直接使用训练集所有特征

# 1.2 正则化回归模型（Ridge和Elastic Net）
cat("Training Ridge regression...\n")
ridge_model <- cv.glmnet(x = x_train, y = y_train, alpha = 0, nfolds = 5, standardize = TRUE)

cat("Training Elastic Net regression...\n")
enet_model <- cv.glmnet(x = x_train, y = y_train, alpha = 0.5, nfolds = 5, standardize = TRUE)

# ---------------------------
# 2. 随机森林（不变）
# ---------------------------
cat("Training Random Forest...\n")
set.seed(1234)
rf_model <- caret::train(Target ~ ., 
                         data = train_df,
                         method = "rf",
                         trControl = fitControl,
                         metric = "RMSE",
                         ntree = 300,
                         tuneLength = 5)

# ---------------------------
# 3. 支持向量机 (SVM)（不变）
# ---------------------------
cat("Training SVM...\n")
svm_data <- data.frame(x_train, Target = y_train) %>% filter(complete.cases(.))
if (nrow(svm_data) > 5) {
  set.seed(1234)
  svm_model <- svm(Target ~ ., data = svm_data, kernel = "radial", cost = 1, gamma = 0.1, scale = TRUE)
} else {
  cat("Skipping SVM - insufficient data\n")
  svm_model <- NULL
}

# ---------------------------
# 4. XGBoost模型（不变）
# ---------------------------
cat("Training XGBoost...\n")
set.seed(1234)
xgb_grid <- expand.grid(
  nrounds = c(100, 300, 500),          
  max_depth = c(3, 5, 7),              
  eta = c(0.01, 0.05, 0.1),            
  gamma = c(0, 0.1),              
  subsample = c(0.7, 0.9),             
  colsample_bytree = c(0.7, 0.9),      
  min_child_weight = c(1, 3)           
)

xgb_model <- caret::train(
  Target ~ ., 
  data = train_df,
  method = "xgbTree",
  trControl = fitControl,
  metric = "RMSE",
  tuneGrid = xgb_grid[1:20, ]
)
best_iteration <- if (!is.null(xgb_model$bestTune$nrounds)) xgb_model$bestTune$nrounds else 100
xgb_native <- xgb_model$finalModel

# ---------------------------
# 5. LightGBM模型（不变）
# ---------------------------
cat("Training LightGBM...\n")
set.seed(1234)
lgb_train <- lgb.Dataset(data = x_train, label = y_train)

# 将所有参数合并到一个列表中
lgb_params <- list(
  objective = "regression",
  metric = "rmse",
  boost_from_average = TRUE,
  num_leaves = 31,          
  learning_rate = 0.05,     
  subsample = 0.7,          
  colsample_bytree = 0.7    
)

# 使用lgb.cv进行交叉验证来选择最佳参数
lgb_cv <- lgb.cv(
  params = lgb_params,
  data = lgb_train,
  nrounds = 500,
  nfold = 5,                
  early_stopping_rounds = 20,
  verbose = 0
)

# 使用最佳迭代次数训练最终模型
lgb_model <- lgb.train(
  params = lgb_params,
  data = lgb_train,
  nrounds = lgb_cv$best_iter,
  verbose = 0
)

# ---------------------------
# 6. 神经网络模型（不变）
# ---------------------------
cat("Training Neural Network...\n")
x_train_nn <- x_train
build_nn_model <- function() {
  model <- keras_model_sequential() %>%
    layer_dense(units = 64, input_shape = ncol(x_train_nn), kernel_regularizer = regularizer_l2(0.01)) %>%
    layer_batch_normalization() %>%
    layer_activation("relu") %>%
    layer_dropout(rate = 0.3) %>%
    layer_dense(units = 32, kernel_regularizer = regularizer_l2(0.01)) %>%
    layer_batch_normalization() %>%
    layer_activation("relu") %>%
    layer_dropout(rate = 0.2) %>%
    layer_dense(units = 1, activation = "linear")
  
  model %>% compile(
    loss = "mean_squared_error",
    optimizer = optimizer_adam(learning_rate = 0.001),
    metrics = c("mean_absolute_error")
  )
  return(model)
}

set.seed(1234)
tf$random$set_seed(1234)
nn_model <- build_nn_model()
history_nn <- nn_model %>% fit(
  x = x_train_nn,
  y = y_train,
  epochs = 200,
  batch_size = 32,
  validation_split = 0.2,
  callbacks = list(
    callback_early_stopping(patience = 20, restore_best_weights = TRUE),
    callback_reduce_lr_on_plateau(factor = 0.5, patience = 5, min_lr = 1e-5)
  ),
  verbose = 0
)

# ---------------------------
# 7. CatBoost模型（新增，不变）
# ---------------------------
cat("Training CatBoost...\n")
set.seed(1234)
catboost_params <- list(
  iterations = 500,
  learning_rate = 0.05,
  depth = 6,
  loss_function = "RMSE",
  eval_metric = "RMSE",
  early_stopping_rounds = 20,
  verbose = 0
)

# 交叉验证确定最佳迭代次数
catboost_cv <- catboost.cv(
  pool = catboost_train,
  params = catboost_params,
  fold_count = 5,
  partition_random_seed = 1234
)

best_iter_catboost <- which.min(catboost_cv$test$RMSE.mean)

# 训练最终模型
catboost_model <- catboost.train(
  catboost_train,  # 直接传递训练池作为第一个参数
  params = c(catboost_params, list(iterations = best_iter_catboost))
)

# ---------------------------
# 8. 集成模型（Stacking，新增OLS作为基础模型，不变）
# ---------------------------
cat("Training Stacking Ensemble...\n")

# 生成基础模型的OOF预测用于训练元模型（新增OLS的OOF预测）
set.seed(1234)
stack_data <- train_df

# OLS OOF预测（新增）
ols_oof <- predict(ols_model, newdata = train_df)
stack_data$ols_pred <- as.numeric(ols_oof)

# 岭回归OOF预测
ridge_oof <- predict(ridge_model, newx = x_train, s = "lambda.min")
stack_data$ridge_pred <- as.numeric(ridge_oof)

# 弹性网络OOF预测
enet_oof <- predict(enet_model, newx = x_train, s = "lambda.min")
stack_data$enet_pred <- as.numeric(enet_oof)

# 随机森林OOF预测
rf_oof <- predict(rf_model, newdata = train_df)
stack_data$rf_pred <- as.numeric(rf_oof)

# XGBoost OOF预测
xgb_oof <- predict(xgb_native, newdata = xgb.DMatrix(x_train), iteration_range = c(1, best_iteration))
stack_data$xgb_pred <- as.numeric(xgb_oof)

# LightGBM OOF预测
lgb_oof <- predict(lgb_model, x_train)
stack_data$lgb_pred <- as.numeric(lgb_oof)

# 神经网络OOF预测
nn_oof <- predict(nn_model, x_train)
stack_data$nn_pred <- as.numeric(nn_oof)

# CatBoost OOF预测
catboost_oof <- catboost.predict(catboost_model, catboost_train)
stack_data$catboost_pred <- as.numeric(catboost_oof)

# 训练元模型（新增ols_pred作为特征）
meta_model <- lm(Target ~ ols_pred + ridge_pred + enet_pred + rf_pred + xgb_pred + 
                   lgb_pred + nn_pred + catboost_pred, data = stack_data)


# ---------------------------
# 主循环：预测各期（新增OLS预测，不变）
# ---------------------------
cat("\nStarting predictions from", min(test_periods), "to", max(test_periods), "...\n")
n_features <- length(non_constant_features)
cat("训练时特征数：", n_features, "，特征列表：", paste(non_constant_features, collapse = ","), "\n")

for (current_period in test_periods) {
  cat("\nPredicting period:", current_period, "\n")
  
  tryCatch({
    test_indices <- which(dat$Timeofdate == current_period)
    if (length(test_indices) == 0) {
      cat("Skipping period", current_period, "\n")
      next
    }
    
    # 准备测试数据（不变）
    df_test <- dat[test_indices, ]
    test_raw <- df_test[, feature_cols, drop = FALSE]
    
    # 处理分类变量（不变）
    has_cat_test <- any(sapply(test_raw, function(x) is.factor(x) | is.character(x)))
    test_features <- if (has_cat_test) {
      dummy_cols(test_raw, remove_selected_columns = TRUE)
    } else {
      as.data.frame(test_raw)
    }
    
    # 严格对齐非时序特征（不变）
    test_features <- test_features[, intersect(names(test_features), non_constant_features), drop = FALSE]
    missing <- setdiff(non_constant_features, names(test_features))
    if (length(missing) > 0) {
      test_features[missing] <- 0  # 补充缺失特征
    }
    test_features <- test_features[non_constant_features]  # 强制顺序
    x_test <- as.matrix(test_features)
    cat("非时序特征数校验：", ncol(x_test), "（预期", n_features, "）\n")
    
    # 为CatBoost准备测试数据（不变）
    catboost_test <- catboost.load_pool(
      data = x_test,
      cat_features = which(colnames(x_test) %in% categorical_vars)
    )
    
    # 模型预测（新增OLS预测，不变）
    dat[test_indices, "Pred_OLS"] <- predict(ols_model, newdata = as.data.frame(x_test))  # OLS预测
    dat[test_indices, "Pred_Ridge"] <- predict(ridge_model, newx = x_test, s = "lambda.min")
    dat[test_indices, "Pred_ENet"] <- predict(enet_model, newx = x_test, s = "lambda.min")
    dat[test_indices, "Pred_RF"] <- predict(rf_model, newdata = as.data.frame(x_test))
    
    if (!is.null(svm_model)) {
      dat[test_indices, "Pred_SVM"] <- predict(svm_model, newdata = as.data.frame(x_test))
    }
    
    # XGBoost预测（不变）
    dtest <- xgb.DMatrix(data = x_test)
    dat[test_indices, "Pred_XGB"] <- predict(xgb_native, newdata = dtest, iteration_range = c(1, best_iteration))
    
    # LightGBM预测（不变）
    dat[test_indices, "Pred_LightGBM"] <- predict(lgb_model, x_test)
    
    # 神经网络预测（不变）
    dat[test_indices, "Pred_NN"] <- predict(nn_model, x_test)
    
    # CatBoost预测（新增，不变）
    dat[test_indices, "Pred_CatBoost"] <- catboost.predict(catboost_model, catboost_test)
    
    # 集成预测（加权平均，不变）
    weights <- c(
      XGB = 0.25, 
      LightGBM = 0.25, 
      CatBoost = 0.25,
      RF = 0.15,
      NN = 0.10
    )
    
    dat[test_indices, "Pred_Ensemble_Wt"] <- 
      (dat[test_indices, "Pred_XGB"] * weights["XGB"] +
         dat[test_indices, "Pred_LightGBM"] * weights["LightGBM"] +
         dat[test_indices, "Pred_CatBoost"] * weights["CatBoost"] +
         dat[test_indices, "Pred_RF"] * weights["RF"] +
         dat[test_indices, "Pred_NN"] * weights["NN"]) / sum(weights)
    
    # Stacking集成预测（新增ols_pred列，不变）
    stack_test <- data.frame(
      c(dat[test_indices, "Pred_OLS"]),  # OLS预测值（新增）
      c(dat[test_indices, "Pred_Ridge"]),
      c(dat[test_indices, "Pred_ENet"]),
      c(dat[test_indices, "Pred_RF"]),
      c(dat[test_indices, "Pred_XGB"]),
      c(dat[test_indices, "Pred_LightGBM"]),
      c(dat[test_indices, "Pred_NN"]),
      c(dat[test_indices, "Pred_CatBoost"])
    )
    colnames(stack_test) <- c("ols_pred", "ridge_pred", "enet_pred", "rf_pred", "xgb_pred", "lgb_pred", "nn_pred", "catboost_pred")  # 新增ols_pred列名
    
    # 处理缺失值（不变）
    if (!"ols_pred" %in% colnames(stack_test)) stack_test$ols_pred <- 0  # OLS列容错
    stack_test[is.na(stack_test)] <- 0
    
    # 生成Stacking预测（不变）
    dat[test_indices, "Pred_Ensemble_Stack"] <- predict(meta_model, newdata = stack_test)
    
    # 定期保存（不变）
    if (current_period %% 10 == 0 || current_period == max(test_periods)) {
      write_dta(dat, "comparison_results.dta", version = 12)
      cat("Results saved at period", current_period, "\n")
    }
  }, error = function(e) {
    cat("Error at period", current_period, ":", e$message, "\n")
  })
}

# 关闭并行集群（不变）
stopCluster(cl)

# 保存最终结果（Stata12格式，不变）
write_dta(dat, "final_comparison_results.dta", version = 12)
cat("All predictions saved as Stata12 format.\n")


