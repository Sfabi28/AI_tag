import pygame
import os
from game import TagGame
from agent_seeker import SeekerTrainer
from agent_hider import HiderTrainer

def train():
    
    game = TagGame()
    coach_seeker = SeekerTrainer()
    coach_hider = HiderTrainer()
    
    record_seeker_score = 0
    record_hider_survival = 0

    max_episodes = int(os.getenv('MAX_EPISODES', '0'))
    try:
        while True:
        
            seeker_states_old = []
            seeker_moves = []
            for i in range(len(game.seekers)):
                state = coach_seeker.get_state(game, i)
                seeker_states_old.append(state)
                action = coach_seeker.get_action(state)
                seeker_moves.append(action)
                
            
            hider_states_old = []
            hider_moves = []
            for i in range(len(game.hiders)):
                state = coach_hider.get_state(game, i)
                hider_states_old.append(state)
                action = coach_hider.get_action(state)
                hider_moves.append(action)
            
            s_rewards, s_dones, s_reasons, h_rewards, h_dones, h_reasons, score = game.play_step(
                seeker_actions=seeker_moves,
                hider_actions=hider_moves
            )
            
            for i in range(len(game.seekers)):
                state_new = coach_seeker.get_state(game, i)
                
                coach_seeker.train_short_memory(seeker_states_old[i], seeker_moves[i], s_rewards[i], state_new, s_dones[i])
                
                coach_seeker.remember(seeker_states_old[i], seeker_moves[i], s_rewards[i], state_new, s_dones[i])
                
            for i in range(len(game.hiders)):
                state_new = coach_hider.get_state(game, i)
                
                coach_hider.train_short_memory(hider_states_old[i], hider_moves[i], h_rewards[i], state_new, h_dones[i])
                
                coach_hider.remember(hider_states_old[i], hider_moves[i], h_rewards[i], state_new, h_dones[i])
                
            if any(s_dones) or any(h_dones):
                game.reset()
                
                coach_seeker.n_games += 1
                coach_hider.n_games += 1
                
                
                coach_seeker.train_long_memory()
                coach_hider.train_long_memory()
                
                
                if score > record_seeker_score:
                    record_seeker_score = score
                    coach_seeker.model.save('model_seeker.pth')

                if coach_hider.n_games % 10 == 0:
                    coach_hider.model.save('model_hider.pth')

                end_reasons = []
                for i, done in enumerate(s_dones):
                    if done:
                        reason = s_reasons[i] if i < len(s_reasons) else 'unknown'
                        end_reasons.append(f'seeker{i}:{reason}')
                for i, done in enumerate(h_dones):
                    if done:
                        reason = h_reasons[i] if i < len(h_reasons) else 'unknown'
                        end_reasons.append(f'hider{i}:{reason}')

                reasons_str = ', '.join(end_reasons) if end_reasons else 'timeout'
                print(f'Partita: {coach_seeker.n_games} | Score (Catture): {score} | Causa: {reasons_str}')
                if max_episodes > 0 and coach_seeker.n_games >= max_episodes:
                    print('Reached max episodes, exiting.')
                    return
    except KeyboardInterrupt:
        print('\nInterrupted by user (Ctrl+C). Saving models and exiting...')
        try:
            coach_seeker.model.save('model_seeker.pth')
            print('Saved seeker model to ./model/model_seeker.pth')
        except Exception:
            pass
        try:
            coach_hider.model.save('model_hider.pth')
            print('Saved hider model to ./model/model_hider.pth')
        except Exception:
            pass
        return

if __name__ == '__main__':
    train()