/*
 * hil_protocol.h
 *
 *  Created on: 2026年11月25日
 *      Author: Loyce Karina
 */

#ifndef HIL_PROTOCOL_H
#define HIL_PROTOCOL_H

#include <stdint.h>
#include <stdbool.h>

// 通信帧头
#define HIL_HEAD_1 0xA5
#define HIL_HEAD_2 0x5A

// 数据帧类型
#define HIL_TYPE_COMMAND 0x01
#define HIL_TYPE_STATUS  0x02

// 数据帧长度
#define HIL_COMMAND_FRAME_SIZE 15
#define HIL_STATUS_FRAME_SIZE  12

// 上位机下发的控制数据
typedef struct
{
    uint8_t seq;

    int16_t target_left;
    int16_t target_right;

    int16_t feedback_left;
    int16_t feedback_right;

} HIL_Command;

// STM32 返回的状态数据
typedef struct
{
    uint8_t seq;

    int16_t pwm_left;
    int16_t pwm_right;

    uint8_t active;

} HIL_Status;

// CRC16 校验函数
uint16_t HIL_CRC16(const uint8_t *data,
                   uint16_t length);

// 逐字节解析接收数据
bool HIL_ParseByte(uint8_t byte,
                   HIL_Command *command);

// 构建状态反馈数据帧
void HIL_BuildStatus(const HIL_Status *status,
                     uint8_t *frame);

#endif
