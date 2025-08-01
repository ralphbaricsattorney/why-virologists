library(shiny)
library(ggplot2)
library(dplyr)

# Load datasets
data1 <- read.csv("rba_censure_shap_values_small.csv")
data2 <- read.csv("unsound_publications_shap_values_small.csv")

# Extract column names for entities (excluding metadata columns)
shap_columns1 <- colnames(data1)[!colnames(data1) %in% c("virologist", "predicted_rogue_probability", "labeled_rogue")]
shap_columns2 <- colnames(data2)[!colnames(data2) %in% c("virologist", "predicted_rogue_probability", "labeled_rogue")]

# Define UI
ui <- fluidPage(
    titlePanel("SHAP values for ElasticNet 'Is a virologist a rogue predictive model?'"),
    sidebarLayout(
        sidebarPanel(
            selectInput("dataset", "Select ElasticNet Model:", choices = c("RBA Censure" = "data1", "Unsound Publications" = "data2")),
            uiOutput("name_selector"),
            verbatimTextOutput("rogue_info")
        ),
        mainPanel(
            plotOutput("shapPlot"),
            plotOutput("rogueHistogram")
        )
    )
)

# Define server
server <- function(input, output, session) {
    selected_data <- reactive({
        if (input$dataset == "data1") {
            data1
        } else {
            data2
        }
    })
    
    shap_columns <- reactive({
        if (input$dataset == "data1") {
            shap_columns1
        } else {
            shap_columns2
        }
    })
    
    output$name_selector <- renderUI({
        selectInput("selected_name", "Select a scientist:", choices = unique(selected_data()$virologist))
    })
    
    output$rogue_info <- renderText({
        req(input$selected_name)
        
        # Filter data for selected virologist
        data <- selected_data()
        selected_row <- data %>% filter(virologist == input$selected_name)
        
        paste(
            "Labeled Rogue:", selected_row$labeled_rogue,
            "\nPredicted Rogue Probability:", round(selected_row$predicted_rogue_probability, 4)
        )
    })
    
    output$shapPlot <- renderPlot({
        req(input$selected_name)
        
        # Filter data for selected virologist
        data <- selected_data()
        selected_row <- data %>% filter(virologist == input$selected_name)
        
        # Gather SHAP values into long format
        shap_values <- data.frame(
            Feature = shap_columns(),
            SHAP = as.numeric(selected_row[shap_columns()])
        )
        
        # Remove NA values
        shap_values <- shap_values %>% filter(!is.na(SHAP))
        
        # Sort by SHAP values
        shap_values <- shap_values %>% arrange(desc(SHAP))
        
        shap_values$sign <- ifelse(shap_values$SHAP >= 0, "Positive", "Negative")
        
        # Create waterfall plot
        ggplot(shap_values, aes(x = reorder(Feature, SHAP), y = SHAP, fill = sign)) +
            geom_bar(stat = "identity") +
            coord_flip() +
            scale_fill_manual(values = c("Negative" = "red", "Positive" = "blue")) +
            labs(title = paste("SHAP Waterfall Plot for", input$selected_name),
                 x = "Feature",
                 y = "SHAP Value") +
            theme_minimal()
    })
    output$rogueHistogram <- renderPlot({
      req(input$selected_name)
      
      # Retrieve selected dataset
      data <- selected_data()
      
      # Get predicted rogue probability of selected virologist
      selected_row <- data %>% filter(virologist == input$selected_name)
      selected_prob <- selected_row$predicted_rogue_probability
      
      # Create histogram with finer bins
      ggplot(data, aes(x = predicted_rogue_probability)) +
        geom_histogram(binwidth = 0.02, fill = "gray", color = "black", alpha = 0.7) +
        geom_vline(aes(xintercept = selected_prob), color = "red", linetype = "dashed", size = 1) +
        labs(title = "Distribution of Predicted Rogue Probability",
             x = "Predicted Rogue Probability",
             y = "Count") +
        theme_minimal()
    })
}

# Run app
shinyApp(ui = ui, server = server)