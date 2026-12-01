import os
import time
from datetime import datetime

import pyautogui


class GestureController:

    def __init__(self):
        self.enabled = False

        self.screen_width, self.screen_height = pyautogui.size()

        # Cursor control
        self.cursor_x = None
        self.cursor_y = None

        self.smoothing = 0.30
        self.fast_smoothing = 0.70
        self.fast_movement_threshold = 100
        self.cursor_deadzone = 2

        # Virtual interaction area
        self.x_min = 0.15
        self.x_max = 0.85
        self.y_min = 0.15
        self.y_max = 0.85

        # Click protection
        self.pinch_armed = True
        self.last_click_time = 0
        self.click_cooldown = 0.8

        # Screenshot protection
        self.peacock_armed = True

        # Proportional scroll control
        self.scroll_start_y = None
        self.last_scroll_time = 0

        self.scroll_cooldown = 0.025
        self.scroll_threshold = 0.003
        self.scroll_sensitivity = 1800
        self.max_scroll_step = 60

        # Safety settings
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

        os.makedirs("screenshots", exist_ok=True)

    def set_enabled(self, value):
        self.enabled = value
        self.reset_tracking()

    def reset_tracking(self):
        self.cursor_x = None
        self.cursor_y = None
        self.scroll_start_y = None

        self.pinch_armed = True
        self.peacock_armed = True

    def no_hand_detected(self):
        self.reset_tracking()

    def process(self, gesture, landmarks):

        if not self.enabled:
            return "Interaction OFF"

        if gesture == "Uncertain":
            return "Waiting for stable gesture"

        # FIST: Pause interaction
        if gesture == "fist":

            self.cursor_x = None
            self.cursor_y = None
            self.scroll_start_y = None

            return "Paused - Fist detected"

        # Re-arm actions after gesture is released
        if gesture != "pinch":
            self.pinch_armed = True

        if gesture != "ok_peacock":
            self.peacock_armed = True

        # OPEN PALM: Move cursor
        if gesture == "open_palm":

            index_tip = landmarks[8]

            x = (
                index_tip.x - self.x_min
            ) / (self.x_max - self.x_min)

            y = (
                index_tip.y - self.y_min
            ) / (self.y_max - self.y_min)

            x = max(0.0, min(1.0, x))
            y = max(0.0, min(1.0, y))

            target_x = int(x * (self.screen_width - 1))
            target_y = int(y * (self.screen_height - 1))

            if self.cursor_x is None:

                self.cursor_x = target_x
                self.cursor_y = target_y

            else:

                dx = target_x - self.cursor_x
                dy = target_y - self.cursor_y

                distance = (dx ** 2 + dy ** 2) ** 0.5

                if distance < self.cursor_deadzone:
                    return "Cursor stable"

                if distance > self.fast_movement_threshold:
                    smoothing = self.fast_smoothing
                else:
                    smoothing = self.smoothing

                self.cursor_x += smoothing * dx
                self.cursor_y += smoothing * dy

            pyautogui.moveTo(
                int(self.cursor_x),
                int(self.cursor_y)
            )

            return "Moving cursor"

        # PINCH: Double-click
        elif gesture == "pinch":

            current_time = time.time()

            if (
                self.pinch_armed
                and current_time - self.last_click_time >= self.click_cooldown
            ):

                pyautogui.doubleClick(interval=0.15)

                self.last_click_time = current_time
                self.pinch_armed = False

                return "Double click"

            return "Pinch detected"

        # PEACE: Proportional scrolling
        elif gesture == "peace":

            current_y = landmarks[9].y
            current_time = time.time()

            if self.scroll_start_y is None:

                self.scroll_start_y = current_y
                return "Peace - Move hand up/down"

            movement = current_y - self.scroll_start_y

            if (
                current_time - self.last_scroll_time
                >= self.scroll_cooldown
            ):

                if abs(movement) >= self.scroll_threshold:

                    scroll_amount = int(
                        abs(movement) * self.scroll_sensitivity
                    )

                    scroll_amount = max(
                        1,
                        min(self.max_scroll_step, scroll_amount)
                    )

                    if movement > 0:

                        pyautogui.scroll(-scroll_amount)
                        status = "Scrolling down"

                    else:

                        pyautogui.scroll(scroll_amount)
                        status = "Scrolling up"

                    self.last_scroll_time = current_time
                    self.scroll_start_y = current_y

                    return status

            return "Peace - Move hand up/down"

        # PEACOCK: Screenshot
        elif gesture == "ok_peacock":

            if self.peacock_armed:

                filename = datetime.now().strftime(
                    "visionhand_%Y%m%d_%H%M%S.png"
                )

                filepath = os.path.join(
                    "screenshots",
                    filename
                )

                pyautogui.screenshot().save(filepath)

                self.peacock_armed = False

                return f"Screenshot saved: {filename}"

            return "Peacock detected"

        return "No action assigned"