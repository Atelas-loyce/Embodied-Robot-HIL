/**
 * @file freertos_integration_example.c
 * @brief 把 LeKiwi 三轮 PID HIL 挂进你现有 STM32CubeIDE FreeRTOS 工程的参考片段
 *
 * 使用方法 (在 D:\Projects\Robot_HIL_Project\firmware 的 freertos.c 或 main.c 中):
 *   1. #include "lekiwi_hil.h"
 *   2. 声明全局句柄: static LeKiwiHIL_t g_hil;
 *   3. 分别把下面 CommunicationTask 和 MotorTask 里的代码放进你对应的任务函数里即可。
 */

#include "FreeRTOS.h"
#include "task.h"
#include "usart.h"
#include "lekiwi_hil.h"

static LeKiwiHIL_t g_hil;

/* -------------------------------------------------------------------------
 * 1. CommunicationTask: 阻塞接收 USART1 单字节拼行，收到 '\n' 立刻算三轮 PID 回发
 * ------------------------------------------------------------------------- */
void StartCommunicationTask(void *argument)
{
    (void)argument;
    LeKiwiHIL_Init(&g_hil, &huart1);

    char rx_buf[96];
    uint16_t rx_idx = 0;
    uint8_t ch = 0;

    for (;;)
    {
        /* 单字节短超时接收 (10ms)，不阻塞其他低优先级任务 */
        if (HAL_UART_Receive(&huart1, &ch, 1, 10) == HAL_OK)
        {
            if (ch == '\r')
            {
                continue;
            }
            if (ch == '\n')
            {
                rx_buf[rx_idx] = '\0';
                if (rx_idx > 2)
                {
                    taskENTER_CRITICAL();
                    LeKiwiHIL_HandleLine(&g_hil, rx_buf, 0.02f);
                    taskEXIT_CRITICAL();
                }
                rx_idx = 0;
            }
            else if (rx_idx < sizeof(rx_buf) - 1)
            {
                rx_buf[rx_idx++] = (char)ch;
            }
            else
            {
                rx_idx = 0; /* 防溢出重置 */
            }
        }
        else
        {
            vTaskDelay(pdMS_TO_TICKS(1));
        }
    }
}

/* -------------------------------------------------------------------------
 * 2. MotorTask: 固定 20ms 周期巡检看门狗 (500ms 断联自动清零急停)
 * ------------------------------------------------------------------------- */
void StartMotorTask(void *argument)
{
    (void)argument;
    TickType_t last_wake = xTaskGetTickCount();

    for (;;)
    {
        taskENTER_CRITICAL();
        LeKiwiHIL_WatchdogCheck(&g_hil, 500);
        taskEXIT_CRITICAL();

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(20));
    }
}
