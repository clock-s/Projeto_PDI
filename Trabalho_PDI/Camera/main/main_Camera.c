#include <stdio.h>
#include <stdlib.h>
#include <sys/param.h>
#include <unistd.h>

#include "esp_log.h"
#include "esp_system.h"
#include "nvs_flash.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// Drivers de Hardware e GPIOs atualizados para v6.x
#include "driver/gpio.h"
#include "driver/sdmmc_host.h"
#include "driver/sdmmc_defs.h"
#include "sdmmc_cmd.h"
#include "esp_vfs_fat.h"

#include "esp_camera.h"
#include "jpeg_decoder.h"
#include "driver/uart.h"
#include "driver/ledc.h"

static const char *TAG = "Camera";
#define MOUNT_POINT "/sdcard"
#define UART UART_NUM_0
#define LED_PIN GPIO_NUM_4

#define BOARD_ESP32CAM_AITHINKER 1

// Mapeamento de Pinos - ESP32CAM (AiThinker)
#ifdef BOARD_ESP32CAM_AITHINKER

#define CAM_PIN_PWDN    32
#define CAM_PIN_RESET   -1 // Software reset
#define CAM_PIN_XCLK     0
#define CAM_PIN_SIOD    26
#define CAM_PIN_SIOC    27

#define CAM_PIN_D7      35
#define CAM_PIN_D6      34
#define CAM_PIN_D5      39
#define CAM_PIN_D4      36
#define CAM_PIN_D3      21
#define CAM_PIN_D2      19
#define CAM_PIN_D1      18
#define CAM_PIN_D0      5
#define CAM_PIN_VSYNC   25
#define CAM_PIN_HREF    23
#define CAM_PIN_PCLK    22

#endif

static camera_config_t camera_config = {
    .pin_pwdn     = CAM_PIN_PWDN,
    .pin_reset    = CAM_PIN_RESET,
    .pin_xclk     = CAM_PIN_XCLK,
    
    // Nomes atualizados no driver de câmera para o barramento I2C/SCCB
    .pin_sccb_sda = CAM_PIN_SIOD,
    .pin_sccb_scl = CAM_PIN_SIOC,

    .pin_d7       = CAM_PIN_D7,
    .pin_d6       = CAM_PIN_D6,
    .pin_d5       = CAM_PIN_D5,
    .pin_d4       = CAM_PIN_D4,
    .pin_d3       = CAM_PIN_D3,
    .pin_d2       = CAM_PIN_D2,
    .pin_d1       = CAM_PIN_D1,
    .pin_d0       = CAM_PIN_D0,
    .pin_vsync    = CAM_PIN_VSYNC,
    .pin_href     = CAM_PIN_HREF,
    .pin_pclk     = CAM_PIN_PCLK,

    .xclk_freq_hz = 20000000,
    .ledc_timer   = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,

    .pixel_format = PIXFORMAT_JPEG,
    .frame_size   = FRAMESIZE_QVGA,

    .jpeg_quality = 10,
    .fb_count     = 2,
    .grab_mode    = CAMERA_GRAB_WHEN_EMPTY
};



static esp_err_t init_camera(void)
{
    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK)
    {
        ESP_LOGE(TAG, "Falha ao inicializar a camera: 0x%x", err);
        return err;
    }


    //sensor_t *s = esp_camera_sensor_get();

    //if(s->id.PID == OV2640_PID){
    //    s->set_brightness(s, 2);
    //    s->set_saturation(s, -5);
    //}


    ESP_LOGI(TAG, "Camera inicializada com sucesso!");
    return ESP_OK;
}

static void init_sdcard(void)
{
    esp_err_t ret = ESP_FAIL;

    esp_vfs_fat_sdmmc_mount_config_t mount_config = {
        .format_if_mount_failed = false,
        .max_files = 5,
        .allocation_unit_size = 16 * 1024
    };
    sdmmc_card_t *card;

    const char mount_point[] = MOUNT_POINT;
    ESP_LOGI(TAG, "Inicializando Cartao SD...");

    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.flags = SDMMC_HOST_FLAG_1BIT;

    sdmmc_slot_config_t slot_config = SDMMC_SLOT_CONFIG_DEFAULT();
    slot_config.width = 1;

    ESP_LOGI(TAG, "Montando sistema de arquivos SD...");
    
    // Resistores de Pull-up internos para o SDMMC (1-line / 4-line modes)
    gpio_set_pull_mode(GPIO_NUM_15, GPIO_PULLUP_ONLY); // CMD
    gpio_set_pull_mode(GPIO_NUM_2,  GPIO_PULLUP_ONLY); // D0
    //gpio_set_pull_mode(GPIO_NUM_4,  GPIO_PULLUP_ONLY); // D1
    gpio_set_pull_mode(GPIO_NUM_12, GPIO_PULLUP_ONLY); // D2
    gpio_set_pull_mode(GPIO_NUM_13, GPIO_PULLUP_ONLY); // D3

    ret = esp_vfs_fat_sdmmc_mount(mount_point, &host, &slot_config, &mount_config, &card);

    if (ret == ESP_OK)
    {
        ESP_LOGI(TAG, "Cartao SD montado com sucesso!");
    }
    else
    {
        ESP_LOGE(TAG, "Falha ao montar o Cartao SD. Erro: %s", esp_err_to_name(ret));
    }
    
}

void init_led(void)
{
    ledc_timer_config_t timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .duty_resolution = LEDC_TIMER_8_BIT,
        .timer_num = LEDC_TIMER_1,
        .freq_hz = 5000,
        .clk_cfg = LEDC_AUTO_CLK
    };

    ledc_timer_config(&timer);

    ledc_channel_config_t channel = {
        .gpio_num = LED_PIN,
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0,
        .intr_type = LEDC_INTR_DISABLE,
        .timer_sel = LEDC_TIMER_0,
        .duty = 0,
        .hpoint = 0
    };

    ledc_channel_config(&channel);
}

void set_brightness(uint8_t brightness)
{
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1, brightness);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1);
}

void app_main(void)
{
    // Inicialização da NVS (obrigatória para o WiFi/Drivers armazenarem estados no ESP-IDF)
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    init_led();
    set_brightness(0);

    const int uart_buffer_size = (320*241 * 2);
    QueueHandle_t uart_queue;

    ret = uart_driver_install(UART, uart_buffer_size, uart_buffer_size, 10, &uart_queue, 0);
    uart_set_line_inverse(UART, UART_SIGNAL_RXD_INV);
    ESP_ERROR_CHECK(ret);


    //gpio_reset_pin(GPIO_NUM_4);
    //gpio_set_direction(GPIO_NUM_4, GPIO_MODE_OUTPUT);
    //gpio_set_level(GPIO_NUM_4, 0);

    camera_fb_t *pic = NULL;
    if(ESP_OK != init_camera()) goto fim;
    init_sdcard();
    

    uint64_t counter = 0;

    //while (1)
    //{

        
        for(int i = 0 ; i < 20 ; i++){
            camera_fb_t *fb = esp_camera_fb_get();

            if(fb != NULL){
                esp_camera_fb_return(fb);
            }
        }

        ESP_LOGI(TAG, "Tirando foto...");
        set_brightness(200);
        

        pic = esp_camera_fb_get();

        
        

        if (!pic) {
            ESP_LOGE(TAG, "Falha ao capturar a foto da camera");
            vTaskDelay(pdMS_TO_TICKS(3000));
            //continue;
            goto fim;
        }

        set_brightness(0);

        counter++;

        char pic_name[64];
        snprintf(pic_name, sizeof(pic_name), MOUNT_POINT "/pic_%llu.rgb565", counter);

        FILE *file = fopen(pic_name, "w");
        if (file != NULL)
        {
            fwrite(pic->buf, 1, pic->len, file);
            fclose(file);
            ESP_LOGI(TAG, "Arquivo salvo com sucesso: %s", pic_name);
        }
        else
        {
            ESP_LOGE(TAG, "Nao foi possivel criar o arquivo no SD");
            //goto fim;
        }


        ESP_LOGI(TAG, "Operação terminada, foto tirada!");



        // Devolve o buffer da foto para o driver utilizar novamente
        printf("\nEnviando\n");

        uart_write_bytes(UART, (const char *)&pic->len, sizeof(pic->len));
        uart_write_bytes(UART, (const char *)pic->buf, pic->len);

        uart_wait_tx_done(UART, portMAX_DELAY);

        // while(index < pic->len){
        //     uint actual_buffer_size = (index + buffer_size < pic->len) ? buffer_size : pic->len - index;

        //     uart_write_bytes(UART, pic->buf + index, actual_buffer_size);
            
        //     index += actual_buffer_size;
        // }
        printf("Enviado\n");






        fim:
        if (pic != NULL) esp_camera_fb_return(pic);
        pic = NULL;
        set_brightness(0);
        esp_camera_deinit();


        

        while (true) {
            printf("Operação finalizada!\n");
            vTaskDelay(pdMS_TO_TICKS(1000));
        }




    //}


    
}