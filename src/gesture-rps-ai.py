import os
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

import cv2
import mediapipe as mp
import time
import random

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Geometry helpers (3D)
def distance_3d(a, b):
    return ((a.x - b.x) ** 2 +
            (a.y - b.y) ** 2 +
            (a.z - b.z) ** 2) ** 0.5


def finger_statuses(hand_landmarks, extend_threshold=0.05):
    pairs = {
        'thumb': (4, 2),
        'index': (8, 6),
        'middle': (12, 10),
        'ring': (16, 14),
        'pinky': (20, 18)
    }

    status = {}
    for name, (tip_id, pip_id) in pairs.items():
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[pip_id]
        d = distance_3d(tip, pip)
        status[name] = (d > extend_threshold)
    return status


def is_fist(hand_landmarks, fold_threshold=0.05):
    finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    folded = 0
    for tip_id, pip_id in finger_pairs:
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[pip_id]
        if distance_3d(tip, pip) < fold_threshold:
            folded += 1
    return folded >= 3


def classify_hand(hand_landmarks, extend_threshold=0.05, fold_threshold=0.05):
    """
    Return ('rock'|'paper'|'scissors'|'unknown', status_dict)
    """
    status = finger_statuses(hand_landmarks, extend_threshold=extend_threshold)

    # PAPER: all five extended
    if all(status[f] for f in ['thumb', 'index', 'middle', 'ring', 'pinky']):
        return 'paper', status

    # SCISSORS: index + middle extended; ring + pinky folded (thumb ignored)
    if status['index'] and status['middle'] and (not status['ring']) and (not status['pinky']):
        return 'scissors', status

    # ROCK: fist
    if is_fist(hand_landmarks, fold_threshold=fold_threshold):
        return 'rock', status

    return 'unknown', status


# --- Game logic helpers ---
def decide_winner(player, ai):
    """
    Returns 'player', 'ai', 'tie', 'invalid'
    """
    if player not in ('rock', 'paper', 'scissors'):
        return 'invalid'
    if player == ai:
        return 'tie'
    wins = {'rock': 'scissors', 'scissors': 'paper', 'paper': 'rock'}
    return 'player' if wins[player] == ai else 'ai'


# ---------------------
# Main loop / UI / Game state
# ---------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Camera not opened")
    exit()

cv2.namedWindow("Sign Language - Hand Tracking", cv2.WINDOW_NORMAL)

# Gesture detection tuning
STABILITY_FRAMES = 5
EXTEND_THRESHOLD = 0.05
FOLD_THRESHOLD = 0.05

# counters for temporal stability
counters = {'rock': 0, 'paper': 0, 'scissors': 0, 'unknown': 0}
stable_label = None    # last stable gesture of player (one of the keys above)

# Game variables
score_player = 0
score_ai = 0
round_state = 'idle'   # 'idle' -> 'countdown' -> 'reveal' -> 'evaluate' -> 'idle'
last_round_time = time.time()
COUNTDOWN = 3.0        # seconds for countdown
REVEAL_DURATION = 2.0  # how long AI choice is shown
INTER_ROUND = 1.0      # pause between rounds
MAX_SCORE = 5
game_over = False
winner_text = ""
round_start_time = None
ai_choice = None
player_choice_at_reveal = None
last_round_result = ""  # stores result text to show between rounds

random.seed()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    frame_gesture = None
    last_status = None

    # --- Per-frame classification (first detected hand) ---
    if results.multi_hand_landmarks and not game_over:
        hand_landmarks = results.multi_hand_landmarks[0]
        # draw all hands
        for hld in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hld, mp_hands.HAND_CONNECTIONS)

        frame_gesture, last_status = classify_hand(
            hand_landmarks,
            extend_threshold=EXTEND_THRESHOLD,
            fold_threshold=FOLD_THRESHOLD
        )
    else:
        # no hands -> reset per-frame counters and stable label (unless game is over we still show winner)
        counters = {k: 0 for k in counters}
        frame_gesture = None
        last_status = None
        stable_label = None

    # Update counters: increment detected gesture, reset others
    if frame_gesture:
        for k in counters:
            if k == frame_gesture:
                counters[k] += 1
            else:
                counters[k] = 0

    # If any counter passed stability threshold, update stable_label
    for k in ('rock', 'paper', 'scissors', 'unknown'):
        if counters[k] > STABILITY_FRAMES:
            stable_label = k

    # --- Game state machine ---
    now = time.time()

    if game_over:
        # do not start new rounds while game over
        pass

    elif round_state == 'idle':
        # automatically start a new round after INTER_ROUND seconds
        if now - last_round_time > INTER_ROUND:
            round_state = 'countdown'
            round_start_time = now
            ai_choice = random.choice(['rock', 'paper', 'scissors'])
            player_choice_at_reveal = None

    elif round_state == 'countdown':
        elapsed = now - round_start_time
        if elapsed >= COUNTDOWN:
            # reveal stage: sample player's stable gesture at the reveal moment
            round_state = 'reveal'
            reveal_time = now
            player_choice_at_reveal = stable_label  # may be None or 'unknown'

    elif round_state == 'reveal':
        # stay in reveal for REVEAL_DURATION seconds, then evaluate
        if now - reveal_time >= REVEAL_DURATION:
            round_state = 'evaluate'

    elif round_state == 'evaluate':
        # determine winner
        player_move = player_choice_at_reveal
        ai_move = ai_choice
        result = decide_winner(player_move, ai_move)

        if result == 'player':
            score_player += 1
            round_msg = f"You win! {player_move} beats {ai_move}"
        elif result == 'ai':
            score_ai += 1
            round_msg = f"AI wins! {ai_move} beats {player_move}"
        elif result == 'tie':
            round_msg = f"Tie: both {ai_move}"
        else:
            round_msg = "Invalid move — no points"

        last_round_result = round_msg

        # check for overall game winner
        if score_player >= MAX_SCORE:
            game_over = True
            winner_text = "YOU WIN THE GAME!"
        elif score_ai >= MAX_SCORE:
            game_over = True
            winner_text = "AI WINS THE GAME!"

        # prepare for next round (unless game over)
        last_round_time = now
        round_state = 'idle'
        ai_choice = None
        player_choice_at_reveal = None

    # --- Drawing UI elements ---
    # 1) debug: instantaneous frame gesture and per-finger status
    if last_status is not None:
        status_text = ''.join([f"{k[0].upper()}:{int(v)} " for k, v in last_status.items()])
    else:
        status_text = "No hand"
    debug_text = f"Gest:{frame_gesture or '-'} | {status_text.strip()}"
    cv2.putText(frame, debug_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

    # 2) counters
    counts_text = f"R:{counters['rock']} P:{counters['paper']} S:{counters['scissors']} U:{counters['unknown']}"
    cv2.putText(frame, counts_text, (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 2)

    # 3) show stable gesture label (player)
    stable_display = f"Player: {stable_label or '-'}"
    cv2.putText(frame, stable_display, (10, frame.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # 4) Game overlay: countdown / AI choice / result
    if game_over:
        # show final winner
        cv2.putText(frame, winner_text, (frame.shape[1]//2 - 220, frame.shape[0]//2 - 20),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 4)
        cv2.putText(frame, "Press R to restart or Q to quit", (frame.shape[1]//2 - 220, frame.shape[0]//2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    else:
        if round_state == 'countdown':
            t = now - round_start_time
            remaining = max(0, int(COUNTDOWN - t) + 1)  # show 3,2,1
            cv2.putText(frame, f"Show move in: {remaining}", (frame.shape[1]//2 - 150, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,255,255), 3)
        elif round_state == 'reveal':
            # show AI's move and indicate capture occurred
            cv2.putText(frame, "AI plays:", (frame.shape[1]//2 - 150, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,200,200), 2)
            if ai_choice:
                cv2.putText(frame, ai_choice.upper(), (frame.shape[1]//2 - 50, 120),
                            cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,200,200), 4)
            cv2.putText(frame, f"Captured: {player_choice_at_reveal or '-'}", (frame.shape[1]//2 - 150, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,200), 2)
        elif round_state == 'idle':
            if last_round_result:
                cv2.putText(frame, last_round_result, (frame.shape[1]//2 - 220, 60),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255,255,255), 2)

    # 5) Scores
    score_text = f"You: {score_player}    AI: {score_ai}    Max: {MAX_SCORE}"
    cv2.putText(frame, score_text, (frame.shape[1] - 380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    # final render
    cv2.imshow("Sign Language - Hand Tracking", frame)
    key = cv2.waitKey(1) & 0xFF

    # Keyboard controls
    if key == ord('q'):
        break
    if key == ord('r') and game_over:
        # restart game
        score_player = 0
        score_ai = 0
        game_over = False
        winner_text = ""
        last_round_result = ""
        last_round_time = time.time()
        round_state = 'idle'
        counters = {k: 0 for k in counters}
        stable_label = None

cap.release()
cv2.destroyAllWindows()