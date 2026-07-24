import time
import sys
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher
from unitree_sdk2py.go2.sport.sport_client import SportClient # Shared with Go2/G1 infrastructure

def main():
    # Initialize communication channel (Empty string auto-detects active network interface)
    # Ensure your system's DDS environment variables target the correct network card (e.g. eth0)
    import pdb; pdb.set_trace()
    ChannelPublisher.initialize(0, "enx00e04c682128")
    
    # Create the Sport Mode client
    client = SportClient()
    client.SetTimeout(5.0)
    client.Init()

    print("Initializing Sport Mode Control...")
    
    # 1. Command the G1 to stand up
    client.StandUp()
    time.sleep(3.0) # Allow time to settle
    
#    print("Moving forward...")
#    # 2. Move forward at 0.2 meters/second
#    # Parameters: vx (forward/back), vy (lateral), omega (turn rate)
#    client.Move(0.2, 0.0, 0.0)
#    time.sleep(4.0)
    
    print("Stopping and sitting...")
    # 3. Halt movement and return to a safe posture
    client.StopMove()
    time.sleep(1.0)
    client.StandDown()

if __name__ == '__main__':
    main()

