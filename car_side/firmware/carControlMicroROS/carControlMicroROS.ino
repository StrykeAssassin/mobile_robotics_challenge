/*
 * carControlMicroROS  (Group 8, rebuilt 1 Dec 2026)
 * micro-ROS (Foxy) port of carControlROSNodevSunny2 for the Arduino Zero.
 *
 * Listens on: micro_ros_arduino_subscriber  (std_msgs/Int32)
 *   value = steering*1000 + throttle   e.g. 97100 = straight, stopped
 * Same throttle logic as Sunny2 (zero 100, forward cap 105, reverse when <= 93,
 * double tap to enter reverse), plus two fixes:
 *   1. isReversing resets on ANY forward command (> 100), not only at 105.
 *   2. No message for 0.5 s -> steering 97, throttle 100 (safe stop).
 *   3. (7 Dec) Brake on stop: a stop (100) right after driving forward holds the ESC's brake
 *      (brakeThrottle) for brakeMs, instead of coasting. At neutral the car rolled 0.4-0.5 m
 *      (up to 1 m) after a stop, more than the driver's 0.45 m stop distance, so it nosed into
 *      what it had stopped for. useBrake = false gives the old behaviour.
 * Start order: run `remote_control` FIRST, then press reset on the Arduino.
 */
#include <micro_ros_arduino.h>
#include <Servo.h>
#include <rcl/rcl.h>
#include <rcl/error_handling.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <std_msgs/msg/int32.h>

#define LED_PIN 13
#define RCCHECK(fn) { rcl_ret_t rc = fn; if (rc != RCL_RET_OK) { error_loop(); } }
#define RCSOFTCHECK(fn) { rcl_ret_t rc = fn; (void)rc; }

rcl_subscription_t subscriber;
std_msgs__msg__Int32 msg;
rclc_executor_t executor;
rclc_support_t support;
rcl_allocator_t allocator;
rcl_node_t node;

Servo steeringServo;
Servo throttleServo;

const int zeroThrottle  = 100;  // brake / neutral
const int forwardCap    = 105;  // fastest forward
const int backwardCap   = 95;   // reverse when <= 95; every reverse runs at 95 (93 was nearly twice forward's push)
const int minThrottle   = 50;   // "select reverse" pulse
const int zeroSteering  = 97;   // straight
const unsigned long timeoutMs = 500;
// FIX 3 (7 Dec): brake on stop. MEASURE on the court: roll-out after a stop from full forward,
// with and without the brake; raise brakeMs / lower brakeThrottle if it still rolls > 0.2 m.
const bool useBrake = true;
const int brakeThrottle = 80;             // below neutral while moving forward = the ESC's brake
const unsigned long brakeMs = 400;        // how long the brake is held
const unsigned long movingMs = 1500;      // only brake if forward was commanded this recently

bool isReversing = 0;
unsigned long lastMsgMs = 0;
unsigned long lastForwardMs = 0;          // last time a forward throttle (> 100) was sent
unsigned long brakeUntilMs = 0;           // braking until then (0 = not braking)

void error_loop() {
  // Could not reach the agent: keep the car stopped and blink fast.
  steeringServo.write(zeroSteering);
  throttleServo.write(zeroThrottle);
  while (1) { digitalWrite(LED_PIN, !digitalRead(LED_PIN)); delay(100); }
}

void stopCar() {
  steeringServo.write(zeroSteering);
  throttleServo.write(zeroThrottle);
  brakeUntilMs = 0;
}

// FIX 3: a stop right after forward driving starts the brake. Below neutral after forward is a brake
// for the ESC, and afterwards it treats the next below-neutral as reverse (that is what the double
// tap below does on purpose), so after a brake the double tap is not needed: isReversing = 1.
bool startBrake(unsigned long now) {
  if (!useBrake || lastForwardMs == 0 || now - lastForwardMs > movingMs) return false;
  brakeUntilMs = now + brakeMs;
  lastForwardMs = 0;
  throttleServo.write(brakeThrottle);
  isReversing = 1;
  return true;
}

void subscription_callback(const void *msgin) {
  const std_msgs__msg__Int32 *m = (const std_msgs__msg__Int32 *)msgin;
  int value = m->data;
  int throttleValue = value % 1000;
  int steeringValue = value / 1000;
  unsigned long now = millis();
  lastMsgMs = now;

  // FIX 3: stop after forward -> brake for brakeMs (the loop releases it); a stop while braking
  // keeps braking; any other command ends the brake.
  if (throttleValue == zeroThrottle) {
    if (brakeUntilMs != 0 && now < brakeUntilMs) { steeringServo.write(steeringValue); return; }
    if (startBrake(now)) { steeringServo.write(steeringValue); return; }
  }
  brakeUntilMs = 0;
  if (throttleValue > zeroThrottle) lastForwardMs = now;

  // FIX 1: any forward command means the ESC is back in forward mode.
  if (throttleValue > zeroThrottle) isReversing = 0;

  // Enter reverse once: brake, select reverse, back to zero (same as Sunny2).
  if (isReversing == 0 && throttleValue <= backwardCap) {
    throttleServo.write(zeroThrottle);
    delay(100);
    throttleServo.write(minThrottle);
    delay(100);
    throttleServo.write(zeroThrottle);
    delay(50);
    isReversing = 1;
  }

  // Limit speeds (same as Sunny2).
  if (throttleValue >= forwardCap)       throttleValue = forwardCap;
  else if (throttleValue <= backwardCap) throttleValue = backwardCap;

  steeringServo.write(steeringValue);
  throttleServo.write(throttleValue);
}

void setup() {
  set_microros_transports();
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);

  steeringServo.attach(6);
  throttleServo.attach(10);
  stopCar();
  delay(2000);

  allocator = rcl_get_default_allocator();
  RCCHECK(rclc_support_init(&support, 0, NULL, &allocator));
  RCCHECK(rclc_node_init_default(&node, "micro_ros_arduino_node", "", &support));
  RCCHECK(rclc_subscription_init_default(
      &subscriber, &node,
      ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
      "micro_ros_arduino_subscriber"));
  RCCHECK(rclc_executor_init(&executor, &support.context, 1, &allocator));
  RCCHECK(rclc_executor_add_subscription(&executor, &subscriber, &msg,
                                         &subscription_callback, ON_NEW_DATA));
  lastMsgMs = millis();
}

void loop() {
  RCSOFTCHECK(rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10)));
  // FIX 3: release the brake to neutral when its time is up.
  if (brakeUntilMs != 0 && millis() >= brakeUntilMs) {
    throttleServo.write(zeroThrottle);
    brakeUntilMs = 0;
  }
  // FIX 2: nothing heard for 0.5 s -> stop (braking first if the car was driving forward).
  if (millis() - lastMsgMs > timeoutMs) {
    if (brakeUntilMs == 0 && !startBrake(millis())) stopCar();
  }
  delay(5);
}
