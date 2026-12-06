/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "cmsis_os.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include "hil_protocol.h"
#include "FreeRTOS.h"
#include "task.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
/* USER CODE BEGIN PTD */

typedef struct
{
    float Kp;
    float Ki;
    float Kd;

    float integral;
    float last_error;

    float dt;

    float output_max;
    float output_min;

} PID_Controller;

/* USER CODE END PTD */
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
ADC_HandleTypeDef hadc1;

UART_HandleTypeDef huart1;

/* Definitions for MotorTask */
osThreadId_t MotorTaskHandle;
const osThreadAttr_t MotorTask_attributes = {
  .name = "MotorTask",
  .stack_size = 256 * 4,
  .priority = (osPriority_t) osPriorityNormal,
};
/* Definitions for SensorTask */
osThreadId_t SensorTaskHandle;
const osThreadAttr_t SensorTask_attributes = {
  .name = "SensorTask",
  .stack_size = 256 * 4,
  .priority = (osPriority_t) osPriorityNormal,
};
/* Definitions for CommunicationTa */
osThreadId_t CommunicationTaHandle;
const osThreadAttr_t CommunicationTa_attributes = {
  .name = "CommunicationTa",
  .stack_size = 512 * 4,
  .priority = (osPriority_t) osPriorityLow,
};
/* Definitions for UartRxTask */
osThreadId_t UartRxTaskHandle;
const osThreadAttr_t UartRxTask_attributes = {
  .name = "UartRxTask",
  .stack_size = 512 * 4,
  .priority = (osPriority_t) osPriorityAboveNormal,
};
/* Definitions for RxByteQueue */
osMessageQueueId_t RxByteQueueHandle;
const osMessageQueueAttr_t RxByteQueue_attributes = {
  .name = "RxByteQueue"
};
/* USER CODE BEGIN PV */

// 左右轮独立的PID控制器
PID_Controller left_motor_pid;
PID_Controller right_motor_pid;

// 上位机发送的最新控制指令
HIL_Command shared_command = {0};

// STM32计算出的最新控制状态
HIL_Status shared_status = {0};

// 最近一次有效指令的接收时间
uint32_t last_command_tick = 0;

// 是否收到过有效控制指令
uint8_t command_received = 0;

// 串口单字节接收变量
uint8_t rx_byte = 0;

// 通信错误统计
volatile uint32_t rx_drop_count = 0;
volatile uint32_t rx_rearm_error_count = 0;
volatile uint32_t tx_error_count = 0;

// 任务运行计数
volatile uint32_t motor_count = 0;
volatile uint32_t sensor_count = 0;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_ADC1_Init(void);
static void MX_USART1_UART_Init(void);
void StartMotorTask(void *argument);
void StartSensorTask(void *argument);
void StartCommunicationTask(void *argument);
void StartUartRxTask(void *argument);

/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_ADC1_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */

  /* USER CODE END 2 */

  /* Init scheduler */
  osKernelInitialize();

  /* USER CODE BEGIN RTOS_MUTEX */
  /* add mutexes, ... */
  /* USER CODE END RTOS_MUTEX */

  /* USER CODE BEGIN RTOS_SEMAPHORES */
  /* add semaphores, ... */
  /* USER CODE END RTOS_SEMAPHORES */

  /* USER CODE BEGIN RTOS_TIMERS */
  /* start timers, add new ones, ... */
  /* USER CODE END RTOS_TIMERS */

  /* Create the queue(s) */
  /* creation of RxByteQueue */
  RxByteQueueHandle = osMessageQueueNew (128, sizeof(uint8_t), &RxByteQueue_attributes);

  /* USER CODE BEGIN RTOS_QUEUES */
  /* add queues, ... */
  /* USER CODE END RTOS_QUEUES */

  /* Create the thread(s) */
  /* creation of MotorTask */
  MotorTaskHandle = osThreadNew(StartMotorTask, NULL, &MotorTask_attributes);

  /* creation of SensorTask */
  SensorTaskHandle = osThreadNew(StartSensorTask, NULL, &SensorTask_attributes);

  /* creation of CommunicationTa */
  CommunicationTaHandle = osThreadNew(StartCommunicationTask, NULL, &CommunicationTa_attributes);

  /* creation of UartRxTask */
  UartRxTaskHandle = osThreadNew(StartUartRxTask, NULL, &UartRxTask_attributes);

  /* USER CODE BEGIN RTOS_THREADS */
  /* add threads, ... */
  /* USER CODE END RTOS_THREADS */

  /* USER CODE BEGIN RTOS_EVENTS */
  /* add events, ... */
  /* USER CODE END RTOS_EVENTS */

  /* Start scheduler */
  osKernelStart();

  /* We should never get here as control is now taken by the scheduler */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};
  RCC_PeriphCLKInitTypeDef PeriphClkInit = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
  PeriphClkInit.PeriphClockSelection = RCC_PERIPHCLK_ADC;
  PeriphClkInit.AdcClockSelection = RCC_ADCPCLK2_DIV6;
  if (HAL_RCCEx_PeriphCLKConfig(&PeriphClkInit) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief ADC1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_ADC1_Init(void)
{

  /* USER CODE BEGIN ADC1_Init 0 */

  /* USER CODE END ADC1_Init 0 */

  ADC_ChannelConfTypeDef sConfig = {0};

  /* USER CODE BEGIN ADC1_Init 1 */

  /* USER CODE END ADC1_Init 1 */

  /** Common config
  */
  hadc1.Instance = ADC1;
  hadc1.Init.ScanConvMode = ADC_SCAN_DISABLE;
  hadc1.Init.ContinuousConvMode = DISABLE;
  hadc1.Init.DiscontinuousConvMode = DISABLE;
  hadc1.Init.ExternalTrigConv = ADC_SOFTWARE_START;
  hadc1.Init.DataAlign = ADC_DATAALIGN_RIGHT;
  hadc1.Init.NbrOfConversion = 1;
  if (HAL_ADC_Init(&hadc1) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure Regular Channel
  */
  sConfig.Channel = ADC_CHANNEL_0;
  sConfig.Rank = ADC_REGULAR_RANK_1;
  sConfig.SamplingTime = ADC_SAMPLETIME_1CYCLE_5;
  if (HAL_ADC_ConfigChannel(&hadc1, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN ADC1_Init 2 */

  /* USER CODE END ADC1_Init 2 */

}

/**
  * @brief USART1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART1_UART_Init(void)
{

  /* USER CODE BEGIN USART1_Init 0 */

  /* USER CODE END USART1_Init 0 */

  /* USER CODE BEGIN USART1_Init 1 */

  /* USER CODE END USART1_Init 1 */
  huart1.Instance = USART1;
  huart1.Init.BaudRate = 115200;
  huart1.Init.WordLength = UART_WORDLENGTH_8B;
  huart1.Init.StopBits = UART_STOPBITS_1;
  huart1.Init.Parity = UART_PARITY_NONE;
  huart1.Init.Mode = UART_MODE_TX_RX;
  huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART1_Init 2 */

  /* USER CODE END USART1_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART1)
    {
        if (osMessageQueuePut(RxByteQueueHandle,
                              &rx_byte, 0, 0) != osOK)
        {
            rx_drop_count++;
        }

        if (HAL_UART_Receive_IT(&huart1,
                                &rx_byte, 1) != HAL_OK)
        {
            rx_rearm_error_count++;
        }
    }
}
void PID_Init(PID_Controller *pid,
              float Kp,
              float Ki,
              float Kd,
              float dt,
              float output_min,
              float output_max)
{
    pid->Kp = Kp;
    pid->Ki = Ki;
    pid->Kd = Kd;

    pid->integral = 0.0f;
    pid->last_error = 0.0f;

    pid->dt = dt;

    pid->output_min = output_min;
    pid->output_max = output_max;
}
float PID_Calculate(PID_Controller *pid,
                    float target,
                    float current)
{
    // 1. 计算当前误差
    float error = target - current;

    // 2. 计算比例项
    float p_out = pid->Kp * error;

    // 3. 计算候选积分及积分项
    float new_integral = pid->integral + error * pid->dt;

    float i_out = pid->Ki * new_integral;

    // 4. 计算微分项
    float d_out = pid->Kd *
                  (error - pid->last_error) / pid->dt;

    // 5. 计算初步输出
    float output = p_out + i_out + d_out;

    // 6. 积分抗饱和保护
    if ((output > pid->output_max && error > 0.0f) ||
        (output < pid->output_min && error < 0.0f))
    {
        i_out = pid->Ki * pid->integral;

        output = p_out + i_out + d_out;
    }
    else
    {
        pid->integral = new_integral;
    }

    // 7. 输出限幅
    if (output > pid->output_max)
    {
        output = pid->output_max;
    }
    else if (output < pid->output_min)
    {
        output = pid->output_min;
    }

    // 8. 保存当前误差
    pid->last_error = error;

    // 9. 返回最终控制量
    return output;
}
/* USER CODE END 4 */

/* USER CODE BEGIN Header_StartMotorTask */
/**
  * @brief  Function implementing the MotorTask thread.
  * @param  argument: Not used
  * @retval None
  */
/* USER CODE END Header_StartMotorTask */
void StartMotorTask(void *argument)
{
  /* USER CODE BEGIN 5 */
	// 初始化左轮PID
	PID_Init(&left_motor_pid,
	         2.0f, 5.0f, 0.0f,
	         0.01f,
	         -1000.0f, 1000.0f);

	// 初始化右轮PID
	PID_Init(&right_motor_pid,
	         2.0f, 5.0f, 0.0f,
	         0.01f,
	         -1000.0f, 1000.0f);

	// 初始化任务运行时间
	uint32_t next_tick = osKernelGetTickCount();

	for (;;)
	{
	    motor_count++;

	    HIL_Command command;
	    HIL_Status status = {0};

	    uint32_t last_tick;
	    uint8_t received;

	    // 读取最新控制指令
	    taskENTER_CRITICAL();

	    command = shared_command;
	    last_tick = last_command_tick;
	    received = command_received;

	    taskEXIT_CRITICAL();

	    // 获取当前系统时间
	    uint32_t now = osKernelGetTickCount();

	    // 记录当前使用的指令序号
	    status.seq = command.seq;

	    // 检查通信是否正常
	    if (received == 1 &&
	        (uint32_t)(now - last_tick) < 100)
	    {
	        // 左轮PID计算
	        status.pwm_left = (int16_t)PID_Calculate(
	            &left_motor_pid,
	            (float)command.target_left,
	            (float)command.feedback_left
	        );

	        // 右轮PID计算
	        status.pwm_right = (int16_t)PID_Calculate(
	            &right_motor_pid,
	            (float)command.target_right,
	            (float)command.feedback_right
	        );

	        // 控制状态有效
	        status.active = 1;
	    }
	    else
	    {
	        // 未收到指令或通信超时
	        status.pwm_left = 0;
	        status.pwm_right = 0;
	        status.active = 0;

	        // 清除左轮PID历史状态
	        left_motor_pid.integral = 0.0f;
	        left_motor_pid.last_error = 0.0f;

	        // 清除右轮PID历史状态
	        right_motor_pid.integral = 0.0f;
	        right_motor_pid.last_error = 0.0f;
	    }

	    // 发布最新控制结果
	    taskENTER_CRITICAL();

	    shared_status = status;

	    taskEXIT_CRITICAL();

	    // 保持100Hz控制频率
	    next_tick += 10;

	    osDelayUntil(next_tick);
	}
  /* USER CODE END 5 */
}

/* USER CODE BEGIN Header_StartSensorTask */
/**
* @brief Function implementing the SensorTask thread.
* @param argument: Not used
* @retval None
*/
/* USER CODE END Header_StartSensorTask */
void StartSensorTask(void *argument)
{
  /* USER CODE BEGIN StartSensorTask */
  /* Infinite loop */
  for(;;)
  {
	  sensor_count++;
	  osDelay(100);
  }
  /* USER CODE END StartSensorTask */
}

/* USER CODE BEGIN Header_StartCommunicationTask */
/**
* @brief Function implementing the CommunicationTa thread.
* @param argument: Not used
* @retval None
*/
/* USER CODE END Header_StartCommunicationTask */
void StartCommunicationTask(void *argument)
{
    /* USER CODE BEGIN StartCommunicationTask */

	// 状态数据帧发送缓冲区
	uint8_t tx_frame[HIL_STATUS_FRAME_SIZE];

	// 初始化任务运行时间
	uint32_t next_tick = osKernelGetTickCount();

	for (;;)
	{
	    HIL_Status status;

	    // 获取最新控制结果
	    taskENTER_CRITICAL();

	    status = shared_status;

	    taskEXIT_CRITICAL();

	    // 构建二进制状态数据帧
	    HIL_BuildStatus(&status, tx_frame);

	    // 通过串口发送完整数据帧
	    if (HAL_UART_Transmit(&huart1,
	                          tx_frame,
	                          HIL_STATUS_FRAME_SIZE,
	                          10) != HAL_OK)
	    {
	        tx_error_count++;
	    }

	    // 保持50Hz通信频率
	    next_tick += 20;

	    osDelayUntil(next_tick);
	}

    /* USER CODE END StartCommunicationTask */
}

/* USER CODE BEGIN Header_StartUartRxTask */
/**
* @brief Function implementing the UartRxTask thread.
* @param argument: Not used
* @retval None
*/
/* USER CODE END Header_StartUartRxTask */
void StartUartRxTask(void *argument)
{
  /* USER CODE BEGIN StartUartRxTask */
	uint8_t received_byte;

	HIL_Command command;

	// 启动串口中断接收
	if (HAL_UART_Receive_IT(&huart1,
	                        &rx_byte, 1) != HAL_OK)
	{
	    rx_rearm_error_count++;
	}

	for (;;)
	{
	    // 从Queue中取出一个字节
	    if (osMessageQueueGet(RxByteQueueHandle,
	                          &received_byte,
	                          NULL,
	                          osWaitForever) == osOK)
	    {
	        // 尝试解析完整的数据帧
	        if (HIL_ParseByte(received_byte, &command))
	        {
	            // 检查速度参数是否合法
	            if (command.target_left >= -1000 &&
	                command.target_left <= 1000 &&
	                command.target_right >= -1000 &&
	                command.target_right <= 1000 &&
	                command.feedback_left >= -1000 &&
	                command.feedback_left <= 1000 &&
	                command.feedback_right >= -1000 &&
	                command.feedback_right <= 1000)
	            {
	                // 获取当前系统时间
	                uint32_t now = osKernelGetTickCount();

	                // 进入临界区
	                taskENTER_CRITICAL();

	                shared_command = command;

	                last_command_tick = now;

	                command_received = 1;

	                // 退出临界区
	                taskEXIT_CRITICAL();
	            }
	        }
	    }
	}
  /* USER CODE END StartUartRxTask */
      }


/**
  * @brief  Period elapsed callback in non blocking mode
  * @note   This function is called  when TIM6 interrupt took place, inside
  * HAL_TIM_IRQHandler(). It makes a direct call to HAL_IncTick() to increment
  * a global variable "uwTick" used as application time base.
  * @param  htim : TIM handle
  * @retval None
  */
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
  /* USER CODE BEGIN Callback 0 */

  /* USER CODE END Callback 0 */
  if (htim->Instance == TIM6)
  {
    HAL_IncTick();
  }
  /* USER CODE BEGIN Callback 1 */

  /* USER CODE END Callback 1 */
}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
