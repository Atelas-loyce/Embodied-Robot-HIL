/**
 * @file lekiwi_hil.h
 * @brief 野火 STM32F103RCT6 + FreeRTOS 三轮全向底盘 PID 硬件在环 (HIL) 模块
 *
 * 协议 (USART1 @ 115200 8N1):
 *   PC -> STM32: "W,<tL>,<tR>,<tB>,<fL>,<fR>,<fB>\n"
 *   STM32 -> PC: "O,<uL>,<uR>,<uB>\n"
 */

#ifndef LEKIWI_HIL_H
#define LEKIWI_HIL_H

#include <stdint.h>
#include "stm32f1xx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float kp;
    float ki;
    float kd;
    float integral;
    float prev_err;
    float out_limit;
} WheelPID_t;

typedef struct {
    UART_HandleTypeDef *huart;
    WheelPID_t pid[3];          /* 0: Left, 1: Right, 2: Back */
    float target_w[3];          /* 上位机发来的目标轮速 (rad/s) */
    float feedback_w[3];        /* MuJoCo 反馈的实测轮速 (rad/s) */
    float output_u[3];          /* PID 计算出的三轮驱动量 (rad/s) */
    uint32_t last_rx_tick;      /* 上次收到有效帧的 HAL_GetTick()，用于 500ms 看门狗 */
    uint8_t estop_active;       /* 1 = 通信超时触发急停 */
} LeKiwiHIL_t;

void LeKiwiHIL_Init(LeKiwiHIL_t *hil, UART_HandleTypeDef *huart);

/* 在 CommunicationTask 中调用: 解析一行以 '\n' 结尾的串口字符串，立即算 PID 并回传 "O,...\n" */
uint8_t LeKiwiHIL_HandleLine(LeKiwiHIL_t *hil, const char *line, float dt_sec);

/* 在 MotorTask (20ms 周期) 中调用: 500ms 断联看门狗保护，超时自动清零输出与积分 */
void LeKiwiHIL_WatchdogCheck(LeKiwiHIL_t *hil, uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif

#endif /* LEKIWI_HIL_H */
