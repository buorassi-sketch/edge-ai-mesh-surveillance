import socket
import struct
import threading
import time
import random
import sys
import json

MCAST_GRP = '239.0.0.1'
MCAST_PORT = 5000
TTL = 2  # Number of hops an alert can travel

class MeshNode:
    def __init__(self, node_id):
        self.node_id = node_id
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        # Bind to the port
        self.sock.bind(('', MCAST_PORT))
        
        # Join multicast group
        mreq = struct.pack("4sl", socket.inet_aton(MCAST_GRP), socket.INADDR_ANY)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        
        # Set TTL for outgoing packets (to limit scope)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        
        # Set non-blocking mode for the receiver thread
        self.sock.settimeout(0.5)
        
        self.running = True
        self.seen_alerts = set()  # To avoid reprocessing duplicates

    def send_alert(self, detection_type, ttl):
        """Broadcast an alert message."""
        message = {
            'node_id': self.node_id,
            'type': detection_type,
            'ttl': ttl,
            'timestamp': time.time(),
            'alert_id': f"{self.node_id}-{time.time()}"  # crude unique ID
        }
        data = json.dumps(message).encode('utf-8')
        self.sock.sendto(data, (MCAST_GRP, MCAST_PORT))
        print(f"Node {self.node_id}: Sent alert: {detection_type}")

    def receive_loop(self):
        """Continuously listen for alerts."""
        while self.running:
            try:
                data, addr = self.sock.recvfrom(1024)
                message = json.loads(data.decode('utf-8'))
                alert_id = message['alert_id']
                
                # Ignore if we've already seen this alert
                if alert_id in self.seen_alerts:
                    continue
                self.seen_alerts.add(alert_id)
                
                print(f"Node {self.node_id}: Received alert from {message['node_id']}: {message['type']}")
                
                # Re-broadcast if TTL > 0
                if message['ttl'] > 0:
                    message['ttl'] -= 1
                    self.sock.sendto(json.dumps(message).encode('utf-8'), (MCAST_GRP, MCAST_PORT))
            except socket.timeout:
                continue
            except Exception as e:
                print(f"Node {self.node_id}: Error: {e}")

    def simulate_detection(self):
        """Simulate a random detection event."""
        while self.running:
            time.sleep(random.uniform(5, 15))  # Random interval
            detection_type = random.choice(['person', 'vehicle', 'animal'])
            self.send_alert(detection_type, TTL)

    def start(self):
        # Start receiver thread
        recv_thread = threading.Thread(target=self.receive_loop)
        recv_thread.daemon = True
        recv_thread.start()
        
        # Start detection simulation (or you can integrate real YOLO here)
        sim_thread = threading.Thread(target=self.simulate_detection)
        sim_thread.daemon = True
        sim_thread.start()
        
        # Keep main thread alive
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.running = False
            print(f"Node {self.node_id} shutting down.")

if __name__ == '__main__':
    node_id = sys.argv[1] if len(sys.argv) > 1 else '1'
    node = MeshNode(node_id)
    node.start()