export interface AudioStreamConfig {
  sampleRate: number;
}

export interface LiveConnectionState {
  isConnected: boolean;
  isStreaming: boolean;
  error: string | null;
}

export interface TranscriptItem {
  id: string;
  sender: 'user' | 'ai';
  text: string;
  isPartial?: boolean;
}

export enum TutorState {
  IDLE = 'IDLE',
  LISTENING = 'LISTENING',
  THINKING = 'THINKING',
  SPEAKING = 'SPEAKING',
}

export type AppMode = 'UNSELECTED' | 'VOICE' | 'CHAT';