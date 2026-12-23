/**
 * @file lekiwi_hil.c
 * @brief 野火 STM32F103RCT6 + FreeRTOS 三轮全向底盘 PID 硬件在环 (HIL) 实现
 *
 * 接入你现有 STM32CubeIDE 工程 (D:\Projects\Robot_HIL_Project\firmware) 仅需 3 步:
 *   1. 把 lekiwi_hil.h / lekiwi_hil.c 拷进 Core/Inc 和 Core/Src；
 *   2. 在 CommunicationTask 启动时调用 LeKiwiHIL_Init(&g_hil, &huart1)；
 *   3. 收到一行 '\n' 结尾串口数据时调用 LeKiwiHIL_HandleLine(&g_hil, rx_line, 0.02f)；
 *      在 MotorTask 里每 20ms 调用一次 LeKiwiHIL_WatchdogCheck(&g_hil, 500)；
 *   (注: 需在 CubeIDE Linker 设置里勾选 "Use float with printf/scanf" 或启用 -u _printf_float -u _scanf_float)
 */

#include "lekiwi_hil.h"
#include <stdio.h>
#include <string.h>

static float clampf(float val, float lo, float hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

void LeKiwiHIL_Init(LeKiwiHIL_t *hil, UART_HandleTypeDef *huart) {
    memset(hil, 0, sizeof(LeKiwiHIL_t));
    hil->huart = huart;
    for (int i = 0; i < 3; i++) {
        hil->pid[i].kp = 1.0f;
        hil->pid[i].ki = 0.25f;
        hil->pid[i].kd = 0.02f;
        hil->pid[i].integral = 0.0f;
        hil->pid[i].prev_err = 0.0f;
        hil->pid[i].out_limit = 6.0f;
    }
    hil->last_rx_tick = HAL_GetTick();
    hil->estop_active = 0;
}

static float pid_step(WheelPID_t *p, float target, float meas, float dt) {
    float err = target - meas;
    p->integral = clampf(p->integral + err * dt, -2.0f, 2.0f);
    float deriv = (err - p->prev_err) / (dt > 0.001f ? dt : 0.02f);
    p->prev_err = err;
    /* 前馈 target + 35% PID 闭环误差修正，与上位机 SIL 模型严格对齐 */
    float out = target + 0.35f * (p->kp * err + p->ki * p->integral + p->kd * deriv);
    return clampf(out, -p->out_limit, p->out_limit);
}

uint8_t LeKiwiHIL_HandleLine(LeKiwiHIL_t *hil, const char *line, float dt_sec) {
    float tL, tR, tB, fL, fR, fB;
    if (line[0] != 'W' || line[1] != ',') {
        return 0;
    }
    if (sscanf(line + 2, "%f,%f,%f,%f,%f,%f", &tL, &tR, &tB, &fL, &fR, &fB) != 6) {
        return 0;
    }

    hil->target_w[0] = tL;
    hil->target_w[1] = tR;
    hil->target_w[2] = tB;
    hil->feedback_w[0] = fL;
    hil->feedback_w[1] = fR;
    hil->feedback_w[2] = fB;
    hil->last_rx_tick = HAL_GetTick();
    hil->estop_active = 0;

    for (int i = 0; i < 3; i++) {
        hil->output_u[i] = pid_step(&hil->pid[i], hil->target_w[i], hil->feedback_w[i], dt_sec);
    }

    char tx_buf[64];
    int len = snprintf(
        tx_buf,
        sizeof(tx_buf),
        "O,%.3f,%.3f,%.3f\n",
        hil->output_u[0],
        hil->output_u[1],
        hil->output_u[2]
    );
    if (len > 0 && hil->huart != NULL) {
        HAL_UART_Transmit(hil->huart, (uint8_t *)tx_buf, (uint16_t)len, 10);
    }
    return 1;
}

void LeKiwiHIL_WatchdogCheck(LeKiwiHIL_t *hil, uint32_t timeout_ms) {
    if ((HAL_GetTick() - hil->last_rx_tick) > timeout_ms) {
        hil->estop_active = 1;
        for (int i = 0; i < 3; i++) {
            hil->target_w[i] = 0.0f;
            hil->output_u[i] = 0.0f;
            hil->pid[i].integral = 0.0f;
            hil->pid[i].prev_err = 0.0f;
        }
    }
}
