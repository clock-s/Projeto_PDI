idf_component_register(
    SRCS "main_Camera.c"
    INCLUDE_DIRS "."
    REQUIRES
        espressif__esp_jpeg
        espressif__esp32-camera
        esp_driver_uart
        esp_driver_gpio
        esp_driver_i2c
        esp_driver_ledc
        esp_driver_sdmmc
        fatfs
        nvs_flash
        driver
        
)