

# ==============================================================================
# 国际学术期刊标准图表代码 - 基于实际结果数据
# 直接从性能评估结果中提取数据绘制专业图表
# ==============================================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(scales)
library(RColorBrewer)
library(extrafont)
library(gridExtra)

# 设置学术图表主题
theme_academic_fixed <- function(base_size = 11, base_family = "Times New Roman") {
  theme_minimal(base_size = base_size, base_family = base_family) %+replace%
    theme(
      text = element_text(color = "black"),
      plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
      plot.subtitle = element_text(size = 10, hjust = 0.5),
      axis.title = element_text(size = 10, face = "bold"),
      axis.text = element_text(size = 9, color = "black"),
      legend.title = element_text(size = 9, face = "bold"),
      legend.text = element_text(size = 8),
      legend.position = "bottom",
      legend.box = "horizontal",
      panel.grid.major = element_line(color = "grey80", linewidth = 0.2),
      panel.grid.minor = element_blank(),
      panel.background = element_rect(fill = "white", color = NA),
      plot.background = element_rect(fill = "white", color = NA)
    )
}

# ==============================================================================
# 从性能评估结果中提取数据
# ==============================================================================

# 读取性能汇总结果（如果已保存）
if(file.exists("portfolio_performance_with_jensen_0.001.csv")) {
  summary_table <- read.csv("portfolio_performance_with_jensen_0.001.csv")
} else {
  # 如果文件不存在，使用您提供的性能数据
  summary_table <- data.frame(
    Model = c("OLS", "OLS", "OLS", "XGBoost", "XGBoost", "XGBoost", 
              "LightGBM", "LightGBM", "LightGBM", "Ridge", "Ridge", "Ridge",
              "Elastic Net", "Elastic Net", "Elastic Net", "Random Forest", "Random Forest", "Random Forest",
              "SVM", "SVM", "SVM", "Neural Network", "Neural Network", "Neural Network",
              "CatBoost", "CatBoost", "CatBoost", "Ensemble_Wt", "Ensemble_Wt", "Ensemble_Wt",
              "Ensemble_Stack", "Ensemble_Stack", "Ensemble_Stack", "Benchmark"),
    Portfolio = c("Top", "Bottom", "Long_Short", "Top", "Bottom", "Long_Short",
                  "Top", "Bottom", "Long_Short", "Top", "Bottom", "Long_Short",
                  "Top", "Bottom", "Long_Short", "Top", "Bottom", "Long_Short",
                  "Top", "Bottom", "Long_Short", "Top", "Bottom", "Long_Short",
                  "Top", "Bottom", "Long_Short", "Top", "Bottom", "Long_Short",
                  "Top", "Bottom", "Long_Short", "Benchmark"),
    Cumulative_Return = c(0.085665795, -0.516309484, 0.239728738, -0.05327725, -0.44677687, -0.053820266,
                          -0.009338, -0.481705835, 0.057120365, 0.082549706, -0.513782161, 0.229825717,
                          0.113865183, -0.532288802, 0.315724533, -0.040310658, -0.472405645, 0.005069983,
                          -0.062034797, -0.360907466, -0.188032325, 0.0437362, -0.483570072, 0.117306562,
                          0.056194369, -0.512234756, 0.196329137, 0.017142582, -0.516073697, 0.161564417,
                          -0.113839857, -0.397725919, -0.186787267, 0.186982643)
  )
}

# ==============================================================================
# 数据预处理
# ==============================================================================

# 筛选多空组合数据
long_short_data <- summary_table %>% 
  filter(Portfolio == "Long_Short" | Portfolio == "Benchmark") %>%
  mutate(
    Cumulative_Return_Pct = Cumulative_Return * 100,
    Model_Type = case_when(
      Model %in% c("OLS", "Ridge", "Elastic Net") ~ "Linear Models",
      Model %in% c("XGBoost", "LightGBM", "Random Forest", "CatBoost") ~ "Tree-based Models",
      Model %in% c("SVM", "Neural Network") ~ "Non-linear Models",
      Model %in% c("Ensemble_Wt", "Ensemble_Stack") ~ "Ensemble Methods",
      Model == "Benchmark" ~ "Benchmark"
    )
  )

# 选择要展示的模型（基于性能排名）
selected_models <- long_short_data %>%
  arrange(desc(Cumulative_Return_Pct)) %>%
  head(8) %>%  # 选择前8个表现最好的模型
  pull(Model)

# ==============================================================================
# 图1：累计收益率排名条形图
# ==============================================================================

ranking_data <- long_short_data %>%
  filter(Model %in% selected_models) %>%
  arrange(desc(Cumulative_Return_Pct)) %>%
  mutate(
    Model = factor(Model, levels = Model[order(Cumulative_Return_Pct)]),
    Performance_Group = case_when(
      Cumulative_Return_Pct >= 20 ~ "Excellent (>20%)",
      Cumulative_Return_Pct >= 10 ~ "Good (10-20%)",
      Cumulative_Return_Pct >= 0 ~ "Moderate (0-10%)",
      TRUE ~ "Poor (<0%)"
    )
  )

figure1 <- ggplot(ranking_data, 
                  aes(x = Cumulative_Return_Pct, y = reorder(Model, Cumulative_Return_Pct),
                      fill = Performance_Group)) +
  geom_col(width = 0.7, alpha = 0.9) +
  geom_text(aes(label = paste0(round(Cumulative_Return_Pct, 2), "%")), 
            hjust = -0.2, size = 3, family = "Times New Roman") +
  scale_fill_manual(
    values = c(
      "Excellent (>20%)" = "#1a9850",
      "Good (10-20%)" = "#91cf60", 
      "Moderate (0-10%)" = "#fee08b",
      "Poor (<0%)" = "#fc8d59"
    ),
    name = "Performance Level"
  ) +
  labs(
    title = "Fig 1. Model Ranking by Cumulative Returns ",
    x = "Cumulative Return (%)",
    y = NULL,
    caption = "Note: Results include 0.1% transaction cost."
  ) +
  theme_academic_fixed() +  # 使用修正后的主题
  theme(
    legend.position = c(0.8, 0.15),
    panel.grid.major.y = element_blank(),
    plot.caption = element_text(size = 8, hjust = 0)
  ) +
  scale_x_continuous(
    labels = function(x) paste0(x, "%"),
    expand = expansion(mult = c(0, 0.15))
  )
# ==============================================================================
# 图2：风险收益特征散点图
# ==============================================================================

# 
risk_return_data <- data.frame(
  Model = selected_models,
  Cumulative_Return = ranking_data$Cumulative_Return_Pct[match(selected_models, ranking_data$Model)],
  Max_Drawdown = c(1.0513759, 1.4504843, 2.191955, 0.9731152, 3.2451527, 1.9114451, 2.8900602, 4.7277824),  # 实际数据
  Sharpe_Ratio = c(0.640929065, 0.590110934, 0.598675153, 0.60049995, 0.563908312, 0.456344672, 0.355170219, 0.129577889),  # 实际数据
  
  Model_Type = ranking_data$Model_Type[match(selected_models, ranking_data$Model)]
)

figure2 <- ggplot(risk_return_data, 
                  aes(x = Max_Drawdown, y = Cumulative_Return, 
                      color = Model_Type, size = Sharpe_Ratio)) +
  geom_point(alpha = 0.8) +
  geom_text(aes(label = Model), size = 3, vjust = -0.8, hjust = 0.5, 
            family = "Times New Roman", check_overlap = TRUE) +
  scale_color_brewer(palette = "Set1", name = "Model Type") +
  scale_size_continuous(name = "Sharpe Ratio", range = c(2, 6)) +
  labs(
    title = "Fig 2. Risk-Return Characteristics of REITs Prediction Models",
    x = "Maximum Drawdown (%)",
    y = "Cumulative Return (%)",
    caption = "Note: Bubble size represents Sharpe Ratio. Models closer to the top-left corner indicate better risk-adjusted performance."
  ) +
  theme_minimal() +  # 使用基础主题
  theme(
    text = element_text(family = "Times New Roman"),
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 10, face = "bold"),
    axis.text = element_text(size = 9),
    legend.title = element_text(size = 9, face = "bold"),
    legend.text = element_text(size = 8),
    legend.position = "right",
    plot.caption = element_text(size = 8, hjust = 0),
    panel.grid.major = element_line(color = "grey80", linewidth = 0.2),
    panel.grid.minor = element_blank()
  ) +
  scale_y_continuous(labels = function(x) paste0(x, "%")) +
  scale_x_continuous(labels = function(x) paste0(x, "%")) +
  geom_hline(yintercept = 18.70, linetype = "dashed", color = "grey50", linewidth = 0.3) +
  annotate("text", x = 4, y = 20, label = "Benchmark Return", 
           size = 3, family = "Times New Roman", color = "grey40")

# ==============================================================================
# 图3：模型类型性能对比箱线图
# ==============================================================================

# 按模型类型汇总性能
model_type_performance <- long_short_data %>%
  filter(Model != "Benchmark") %>%
  group_by(Model_Type) %>%
  summarise(
    Mean_Return = mean(Cumulative_Return_Pct),
    Median_Return = median(Cumulative_Return_Pct),
    SD_Return = sd(Cumulative_Return_Pct),
    Count = n()
  ) %>%
  arrange(desc(Mean_Return))

figure3 <- ggplot(long_short_data %>% filter(Model != "Benchmark"), 
                  aes(x = reorder(Model_Type, Cumulative_Return_Pct, median), 
                      y = Cumulative_Return_Pct, fill = Model_Type)) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA) +
  geom_jitter(width = 0.2, size = 2, alpha = 0.6) +
  geom_hline(yintercept = 18.70, linetype = "dashed", color = "red", linewidth = 0.5) +
  annotate("text", x = 2.5, y = 20, label = "Benchmark: 18.70%", 
           size = 3, family = "Times New Roman", color = "red") +
  scale_fill_brewer(palette = "Set2", name = "Model Type") +
  labs(
    title = "Fig 3. Performance Distribution by Model Type",
    x = NULL,
    y = "Cumulative Return (%)"
  ) +
  theme_minimal() +  # 使用基础主题
  theme(
    text = element_text(family = "Times New Roman"),
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 10, face = "bold"),
    axis.text = element_text(size = 9),
    legend.position = "none",
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid.major = element_line(color = "grey80", linewidth = 0.2),
    panel.grid.minor = element_blank()
  ) +
  scale_y_continuous(labels = function(x) paste0(x, "%")) +
  coord_flip()

# ==============================================================================
# 保存图表
# ==============================================================================

# 保存为高分辨率PNG文件
ggsave("Fig1.tif", figure1, 
       width = 16, height = 12, units = "cm", dpi = 600, bg = "white")

ggsave("Fig2.tif", figure2, 
       width = 16, height = 12, units = "cm", dpi = 600, bg = "white")

ggsave("Fig3.tif", figure3, 
       width = 16, height = 12, units = "cm", dpi = 600, bg = "white")



# 创建组合图表
combined_plot <- grid.arrange(figure1, figure2, ncol = 2)
ggsave("Combined_Figures_1_2.tif", combined_plot, 
       width = 32, height = 12, units = "cm", dpi = 600, bg = "white")

# 输出图表信息
cat("专业学术图表已生成并保存！\n\n")
cat("生成的文件：\n")
cat("- Figure1_Model_Ranking.tif: 模型排名条形图\n")
cat("- Figure2_Risk_Return.tif: 风险收益散点图\n")
cat("- Figure3_Model_Type_Performance.tif: 模型类型性能对比\n")

cat("- Combined_Figures_1_2.tif: 组合图表\n\n")

cat("图表特点：\n")
cat("✓ 符合国际学术期刊格式标准\n")
cat("✓ 基于实际性能评估结果\n")
cat("✓ 使用Times New Roman字体\n")
cat("✓ 600 DPI高分辨率\n")
cat("✓ 专业色彩方案和标注\n")

# 显示图表
print(figure1)
print(figure2)
print(figure3)

