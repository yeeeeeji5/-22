import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, LiveServerMessage, Modality, Chat, GenerateContentResponse } from '@google/genai';
import { Mic, MicOff, BookOpen, GraduationCap, Volume2, History, MessageSquare, Send, User, ChevronRight, Trash2 } from 'lucide-react';
import AudioVisualizer from './components/AudioVisualizer';
import { 
  base64ToArrayBuffer, 
  createPcmBlob, 
  decodeAudioData 
} from './utils/audioUtils';
import { 
  SYSTEM_INSTRUCTION, 
  MODEL_NAME, 
  VOICE_NAME, 
  SAMPLE_RATE_INPUT, 
  SAMPLE_RATE_OUTPUT 
} from './constants';
import { TranscriptItem, TutorState, AppMode } from './types';

const App: React.FC = () => {
  // --- State ---
  const [mode, setMode] = useState<AppMode>('UNSELECTED');
  const [isConnected, setIsConnected] = useState(false);
  const [tutorState, setTutorState] = useState<TutorState>(TutorState.IDLE);
  const [transcripts, setTranscripts] = useState<TranscriptItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Chat Mode Specific State
  const [chatInput, setChatInput] = useState('');
  const [isChatProcessing, setIsChatProcessing] = useState(false);
  
  // --- Refs for Audio & WebSocket ---
  const aiRef = useRef<GoogleGenAI | null>(null);
  
  // Voice Mode Refs
  const sessionPromiseRef = useRef<Promise<any> | null>(null);
  const audioContextInputRef = useRef<AudioContext | null>(null);
  const audioContextOutputRef = useRef<AudioContext | null>(null);
  const inputAnalyserRef = useRef<AnalyserNode | null>(null);
  const outputAnalyserRef = useRef<AnalyserNode | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const audioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  
  // Chat Mode Refs
  const chatSessionRef = useRef<Chat | null>(null);

  // --- Transcripts Ref for avoiding closure staleness ---
  const currentInputTranscriptionRef = useRef('');
  const currentOutputTranscriptionRef = useRef('');

  // --- Initialize GenAI ---
  useEffect(() => {
    if (process.env.API_KEY) {
      aiRef.current = new GoogleGenAI({ apiKey: process.env.API_KEY });
    } else {
      setError("API Key is missing in environment variables.");
    }
    
    return () => {
      disconnectSession();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // --- Persistence Logic ---
  useEffect(() => {
    if (mode !== 'UNSELECTED') {
      localStorage.setItem(`HISTORY_${mode}`, JSON.stringify(transcripts));
    }
  }, [transcripts, mode]);

  // --- Mode Selection Handler ---
  const handleModeSelect = (selectedMode: AppMode) => {
    setMode(selectedMode);
    
    // Load History
    const saved = localStorage.getItem(`HISTORY_${selectedMode}`);
    const initialTranscripts: TranscriptItem[] = saved ? JSON.parse(saved) : [];
    setTranscripts(initialTranscripts);

    if (selectedMode === 'CHAT') {
      initializeChatSession(initialTranscripts);
    }
  };

  const clearHistory = () => {
    if (window.confirm('대화 기록을 모두 삭제하시겠습니까?')) {
      setTranscripts([]);
      localStorage.removeItem(`HISTORY_${mode}`);
      
      // If in chat mode, we need to reset the chat session to clear context
      if (mode === 'CHAT') {
        initializeChatSession([]);
      }
    }
  };

  // --- Chat Mode Logic ---
  const initializeChatSession = (historyItems: TranscriptItem[]) => {
    if (!aiRef.current) return;

    // Convert TranscriptItem[] to Gemini Content format
    // Filter out partials or errors if necessary, though our type is simple
    const history = historyItems.map(item => ({
      role: item.sender === 'user' ? 'user' : 'model',
      parts: [{ text: item.text }],
    }));

    // Use a standard model for text chat with history
    chatSessionRef.current = aiRef.current.chats.create({
      model: 'gemini-2.5-flash',
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
      },
      history: history
    });

    // Add initial greeting ONLY if history is empty
    if (historyItems.length === 0) {
      addTranscript('ai', "한국사, 무엇이 궁금하니? 내가 뭘 가르쳐 줄까?");
    }
  };

  const handleChatSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!chatInput.trim() || !chatSessionRef.current || isChatProcessing) return;

    const message = chatInput;
    setChatInput('');
    addTranscript('user', message);
    setIsChatProcessing(true);

    try {
      const result = await chatSessionRef.current.sendMessageStream({ message });
      
      const responseId = Date.now().toString();
      let fullText = '';
      
      // Optimistic update for AI response
      setTranscripts(prev => [...prev, { id: responseId, sender: 'ai', text: '', isPartial: true }]);

      for await (const chunk of result) {
        const c = chunk as GenerateContentResponse;
        if (c.text) {
          fullText += c.text;
          setTranscripts(prev => 
            prev.map(t => t.id === responseId ? { ...t, text: fullText, isPartial: false } : t)
          );
        }
      }
    } catch (err: any) {
      console.error(err);
      setError("메시지 전송 중 오류가 발생했습니다.");
    } finally {
      setIsChatProcessing(false);
    }
  };

  // --- Voice Mode Logic ---
  const disconnectSession = useCallback(() => {
    // 1. Stop Microphone Stream
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    
    // 2. Disconnect Script Processor
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }

    // 3. Stop Audio Sources (Speaking)
    audioSourcesRef.current.forEach(source => {
      try { source.stop(); } catch (e) {}
    });
    audioSourcesRef.current.clear();

    // 4. Close Audio Contexts
    if (audioContextInputRef.current?.state !== 'closed') {
      audioContextInputRef.current?.close();
    }
    if (audioContextOutputRef.current?.state !== 'closed') {
      audioContextOutputRef.current?.close();
    }
    
    // 5. Reset State
    setIsConnected(false);
    setTutorState(TutorState.IDLE);
    sessionPromiseRef.current = null;
    nextStartTimeRef.current = 0;
  }, []);

  const startVoiceSession = async () => {
    if (!aiRef.current) return;
    setError(null);

    try {
      // Get Microphone Access First to check permissions/availability
      let stream: MediaStream;
      try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (e: any) {
          if (e.name === 'NotFoundError' || e.name === 'DevicesNotFoundError') {
             throw new Error("마이크를 찾을 수 없습니다. 장치를 확인해주세요.");
          }
          if (e.name === 'NotAllowedError' || e.name === 'PermissionDeniedError') {
             throw new Error("마이크 권한이 거부되었습니다. 브라우저 설정에서 허용해주세요.");
          }
          throw e;
      }
      streamRef.current = stream;

      // Setup Audio Contexts (only after mic is confirmed)
      audioContextInputRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE_INPUT });
      audioContextOutputRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE_OUTPUT });
      
      // Analysers for Visualization
      inputAnalyserRef.current = audioContextInputRef.current.createAnalyser();
      inputAnalyserRef.current.fftSize = 256;
      
      outputAnalyserRef.current = audioContextOutputRef.current.createAnalyser();
      outputAnalyserRef.current.fftSize = 256;
      outputAnalyserRef.current.connect(audioContextOutputRef.current.destination);

      // Connect to Gemini Live
      sessionPromiseRef.current = aiRef.current.live.connect({
        model: MODEL_NAME,
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: VOICE_NAME } },
          },
          systemInstruction: SYSTEM_INSTRUCTION,
          inputAudioTranscription: { model: "google-provided-model" },
          outputAudioTranscription: { model: "google-provided-model" },
        },
        callbacks: {
          onopen: () => {
            console.log('Gemini Live Connection Opened');
            setIsConnected(true);
            setTutorState(TutorState.LISTENING);
            
            // Setup Microphone Stream Processing
            if (!audioContextInputRef.current || !streamRef.current) return;
            
            const source = audioContextInputRef.current.createMediaStreamSource(streamRef.current);
            source.connect(inputAnalyserRef.current!);
            
            const processor = audioContextInputRef.current.createScriptProcessor(4096, 1, 1);
            processorRef.current = processor;
            
            processor.onaudioprocess = (e) => {
              const inputData = e.inputBuffer.getChannelData(0);
              const blob = createPcmBlob(inputData);
              
              if (sessionPromiseRef.current) {
                sessionPromiseRef.current.then(session => {
                  session.sendRealtimeInput({ media: blob });
                });
              }
            };
            
            source.connect(processor);
            processor.connect(audioContextInputRef.current.destination);
            
            // Trigger initial greeting
            if (sessionPromiseRef.current) {
                sessionPromiseRef.current.then(session => {
                    session.sendRealtimeInput({ 
                        content: [{ text: "Start the session now with the greeting defined in system instruction." }] 
                    });
                });
            }
          },
          onmessage: async (message: LiveServerMessage) => {
            handleLiveMessage(message);
          },
          onclose: () => {
            console.log('Gemini Live Connection Closed');
            disconnectSession();
          },
          onerror: (err) => {
            console.error('Gemini Live Error', err);
            setError("Connection error. Please try again.");
            disconnectSession();
          }
        }
      });
      
    } catch (err: any) {
      console.error(err);
      setError(err.message || "Failed to start session");
      disconnectSession();
    }
  };

  const handleLiveMessage = async (message: LiveServerMessage) => {
    // 1. Handle Audio Output (Model Speaking)
    const base64Audio = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
    if (base64Audio && audioContextOutputRef.current && outputAnalyserRef.current) {
      setTutorState(TutorState.SPEAKING);
      
      const ctx = audioContextOutputRef.current;
      nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
      
      try {
        const audioBuffer = await decodeAudioData(
            base64ToArrayBuffer(base64Audio), 
            ctx, 
            SAMPLE_RATE_OUTPUT
        );
        
        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(outputAnalyserRef.current);
        
        source.addEventListener('ended', () => {
          audioSourcesRef.current.delete(source);
          if (audioSourcesRef.current.size === 0) {
             setTutorState(TutorState.LISTENING);
          }
        });
        
        source.start(nextStartTimeRef.current);
        nextStartTimeRef.current += audioBuffer.duration;
        audioSourcesRef.current.add(source);
      } catch (e) {
        console.error("Error decoding/playing audio", e);
      }
    }

    // 2. Handle Interruption
    if (message.serverContent?.interrupted) {
      console.log('Interrupted');
      audioSourcesRef.current.forEach(src => src.stop());
      audioSourcesRef.current.clear();
      nextStartTimeRef.current = 0;
      setTutorState(TutorState.LISTENING);
      currentOutputTranscriptionRef.current = ''; 
    }

    // 3. Handle Transcriptions
    const inputTranscriptText = message.serverContent?.inputTranscription?.text;
    if (inputTranscriptText) {
       currentInputTranscriptionRef.current += inputTranscriptText;
    }
    
    const outputTranscriptText = message.serverContent?.outputTranscription?.text;
    if (outputTranscriptText) {
        currentOutputTranscriptionRef.current += outputTranscriptText;
    }

    if (message.serverContent?.turnComplete) {
      setTutorState(TutorState.LISTENING);
      
      if (currentInputTranscriptionRef.current.trim()) {
        addTranscript('user', currentInputTranscriptionRef.current);
        currentInputTranscriptionRef.current = '';
      }
      
      if (currentOutputTranscriptionRef.current.trim()) {
        addTranscript('ai', currentOutputTranscriptionRef.current);
        currentOutputTranscriptionRef.current = '';
      }
    }
  };

  const addTranscript = (sender: 'user' | 'ai', text: string) => {
    setTranscripts(prev => [
      ...prev,
      { id: Date.now().toString() + Math.random(), sender, text }
    ]);
  };

  // Auto-scroll transcript
  const transcriptEndRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [transcripts]);


  // --- Render: Selection Screen ---
  if (mode === 'UNSELECTED') {
    return (
      <div className="min-h-screen bg-stone-100 flex items-center justify-center p-4">
        <div className="max-w-4xl w-full bg-white rounded-3xl shadow-2xl overflow-hidden flex flex-col md:flex-row">
          {/* Left Side: Brand */}
          <div className="md:w-1/2 bg-orange-600 p-12 text-white flex flex-col justify-between relative overflow-hidden">
             <div className="absolute inset-0 opacity-10" style={{ backgroundImage: 'radial-gradient(circle at 20% 50%, white 1px, transparent 1px)', backgroundSize: '30px 30px' }}></div>
             <div>
                <div className="inline-flex p-3 bg-white/20 rounded-xl mb-6 backdrop-blur-sm">
                   <BookOpen className="w-8 h-8" />
                </div>
                <h1 className="text-4xl font-bold mb-4 leading-tight">리얼휴먼<br/>한국사 과외 AI</h1>
                <p className="text-orange-100 text-lg">당신만을 위한 1:1 역사 선생님과<br/>지금 바로 대화를 시작하세요.</p>
             </div>
             <div className="mt-12 text-sm text-orange-200 font-medium">
               Powered by Google Gemini
             </div>
          </div>
          
          {/* Right Side: Options */}
          <div className="md:w-1/2 p-12 flex flex-col justify-center gap-6">
             <h2 className="text-2xl font-bold text-stone-800 mb-2">수업 방식을 선택해주세요</h2>
             
             <button 
                onClick={() => handleModeSelect('VOICE')}
                className="group relative flex items-center gap-4 p-6 rounded-2xl border-2 border-stone-100 hover:border-orange-500 hover:bg-orange-50 transition-all duration-300 text-left"
             >
                <div className="p-4 bg-orange-100 text-orange-600 rounded-xl group-hover:bg-orange-600 group-hover:text-white transition-colors">
                  <Mic className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-lg font-bold text-stone-800">음성 대화 (Voice)</h3>
                  <p className="text-sm text-stone-500">마이크를 사용해 실제 과외처럼<br/>선생님과 대화합니다.</p>
                </div>
                <ChevronRight className="absolute right-6 text-stone-300 group-hover:text-orange-500 transition-colors" />
             </button>

             <button 
                onClick={() => handleModeSelect('CHAT')}
                className="group relative flex items-center gap-4 p-6 rounded-2xl border-2 border-stone-100 hover:border-blue-500 hover:bg-blue-50 transition-all duration-300 text-left"
             >
                <div className="p-4 bg-blue-100 text-blue-600 rounded-xl group-hover:bg-blue-600 group-hover:text-white transition-colors">
                  <MessageSquare className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-lg font-bold text-stone-800">채팅 대화 (Chat)</h3>
                  <p className="text-sm text-stone-500">텍스트로 질문하고 답변을 받으며<br/>학습합니다.</p>
                </div>
                <ChevronRight className="absolute right-6 text-stone-300 group-hover:text-blue-500 transition-colors" />
             </button>
          </div>
        </div>
      </div>
    );
  }

  // --- Render: Main App ---
  return (
    <div className="min-h-screen bg-stone-100 flex flex-col items-center p-4 md:p-8">
      
      {/* Header */}
      <header className="w-full max-w-5xl flex items-center justify-between mb-8">
        <div className="flex items-center gap-3 cursor-pointer" onClick={() => setMode('UNSELECTED')}>
            <div className={`p-3 rounded-xl shadow-lg ${mode === 'VOICE' ? 'bg-orange-600' : 'bg-blue-600'}`}>
                <BookOpen className="text-white w-6 h-6" />
            </div>
            <div>
                <h1 className="text-2xl font-bold text-stone-800 tracking-tight">리얼휴먼 한국사 과외 AI</h1>
                <p className="text-sm text-stone-500 font-medium">
                  {mode === 'VOICE' ? '음성 대화 모드' : '채팅 대화 모드'}
                </p>
            </div>
        </div>
        
        {mode === 'VOICE' && (
          <div className="flex items-center gap-2 px-4 py-2 bg-white rounded-full shadow-sm border border-stone-200">
             <span className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-500 animate-pulse' : 'bg-red-400'}`}></span>
             <span className="text-xs font-bold text-stone-600 uppercase">
               {isConnected ? 'LIVE SESSION' : 'OFFLINE'}
             </span>
          </div>
        )}
      </header>

      {/* Main Content Grid */}
      <main className="w-full max-w-5xl grid grid-cols-1 lg:grid-cols-3 gap-6 flex-grow h-[calc(100vh-12rem)]">
        
        {/* Left Panel */}
        <div className="lg:col-span-1 flex flex-col gap-6 h-full">
           {/* Info / Controls Card */}
           <div className="bg-white rounded-3xl shadow-xl overflow-hidden border border-stone-200 relative flex-grow flex flex-col">
              <div className={`absolute top-0 left-0 w-full h-2 bg-gradient-to-r ${mode === 'VOICE' ? 'from-orange-500 to-amber-500' : 'from-blue-500 to-cyan-500'}`}></div>
              
              <div className="p-8 flex flex-col items-center text-center flex-grow">
                 <div className="w-24 h-24 rounded-full bg-stone-100 flex items-center justify-center mb-6 shadow-inner">
                    <User className={`w-12 h-12 ${mode === 'VOICE' ? 'text-orange-500' : 'text-blue-500'}`} />
                 </div>
                 <h2 className="text-xl font-bold text-stone-800 mb-2">한국사 선생님</h2>
                 <p className="text-stone-500 text-sm leading-relaxed mb-8">
                   안녕하세요! 역사에 대해<br/>무엇이든 물어보세요.<br/>친절하게 알려드릴게요.
                 </p>

                 {/* Voice Mode Visualizer */}
                 {mode === 'VOICE' && (
                   <div className="w-full mt-auto space-y-4">
                        <div className="relative w-full">
                            <AudioVisualizer 
                                analyser={outputAnalyserRef.current} 
                                isActive={tutorState === TutorState.SPEAKING} 
                                color="#ea580c"
                            />
                        </div>
                        <div className="relative w-full">
                            <AudioVisualizer 
                                analyser={inputAnalyserRef.current} 
                                isActive={isConnected} 
                                color="#3b82f6" 
                            />
                        </div>
                   </div>
                 )}
              </div>

              {/* Voice Controls */}
              {mode === 'VOICE' && (
                <div className="p-6 bg-stone-50 border-t border-stone-100 flex justify-center">
                    {!isConnected ? (
                        <button 
                            onClick={startVoiceSession}
                            className="w-full flex items-center justify-center gap-3 bg-stone-900 hover:bg-stone-800 text-white px-6 py-4 rounded-xl font-bold shadow-lg hover:shadow-xl transition-all"
                        >
                            <Mic className="w-5 h-5" />
                            과외 시작하기
                        </button>
                    ) : (
                        <button 
                            onClick={disconnectSession}
                            className="w-full flex items-center justify-center gap-3 bg-red-100 hover:bg-red-200 text-red-600 px-6 py-4 rounded-xl font-bold transition-colors border border-red-200"
                        >
                            <MicOff className="w-5 h-5" />
                            수업 종료
                        </button>
                    )}
                </div>
              )}
           </div>
        </div>

        {/* Right Panel: Transcript / Chat Area */}
        <div className="lg:col-span-2 bg-white rounded-3xl shadow-lg border border-stone-200 flex flex-col overflow-hidden h-full relative">
            <div className="p-4 bg-stone-50 border-b border-stone-200 flex items-center justify-between sticky top-0 z-10">
                <div className="flex items-center gap-2">
                    <History className="w-4 h-4 text-stone-500" />
                    <h2 className="font-semibold text-stone-700">
                    {mode === 'VOICE' ? '실시간 대화 기록' : '채팅'}
                    </h2>
                </div>
                {transcripts.length > 0 && (
                    <button 
                        onClick={clearHistory}
                        className="p-1.5 text-stone-400 hover:text-red-500 hover:bg-red-50 rounded-lg transition-colors"
                        title="기록 삭제"
                    >
                        <Trash2 className="w-4 h-4" />
                    </button>
                )}
            </div>
            
            {/* Messages Area */}
            <div className="flex-grow overflow-y-auto p-6 space-y-6 scrollbar-hide bg-white">
                {transcripts.length === 0 && (
                    <div className="h-full flex flex-col items-center justify-center text-stone-400 text-sm opacity-60">
                        {mode === 'VOICE' ? (
                          <>
                            <p>아직 대화 내용이 없습니다.</p>
                            <p className="mt-2">"과외 시작하기"를 눌러주세요.</p>
                          </>
                        ) : (
                          <p>대화를 불러오는 중...</p>
                        )}
                    </div>
                )}
                
                {transcripts.map((item) => (
                    <div key={item.id} className={`flex flex-col ${item.sender === 'user' ? 'items-end' : 'items-start'}`}>
                        <div className={`flex items-end gap-2 max-w-[90%] ${item.sender === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                           {/* Avatar */}
                           <div className={`w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 ${item.sender === 'user' ? 'bg-stone-200' : (mode === 'VOICE' ? 'bg-orange-100' : 'bg-blue-100')}`}>
                              {item.sender === 'user' ? <User className="w-4 h-4 text-stone-500" /> : <GraduationCap className={`w-4 h-4 ${mode === 'VOICE' ? 'text-orange-600' : 'text-blue-600'}`} />}
                           </div>
                           
                           {/* Bubble */}
                           <div className={`rounded-2xl px-5 py-3 text-[15px] leading-relaxed shadow-sm ${
                              item.sender === 'user' 
                              ? (mode === 'VOICE' ? 'bg-orange-600 text-white rounded-tr-none' : 'bg-blue-600 text-white rounded-tr-none')
                              : 'bg-stone-100 text-stone-800 rounded-tl-none border border-stone-200'
                           }`}>
                              {item.text}
                           </div>
                        </div>
                    </div>
                ))}
                <div ref={transcriptEndRef} />
            </div>

            {/* Chat Input Area */}
            {mode === 'CHAT' && (
               <div className="p-4 bg-white border-t border-stone-100">
                  <form onSubmit={handleChatSubmit} className="relative flex items-center gap-2">
                     <input 
                        type="text"
                        value={chatInput}
                        onChange={(e) => setChatInput(e.target.value)}
                        placeholder="궁금한 내용을 입력하세요..."
                        className="w-full bg-stone-50 text-stone-800 placeholder-stone-400 rounded-xl px-4 py-4 pr-12 border border-stone-200 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent transition-all"
                        disabled={isChatProcessing}
                     />
                     <button 
                        type="submit" 
                        disabled={!chatInput.trim() || isChatProcessing}
                        className="absolute right-2 p-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 disabled:hover:bg-blue-600 transition-colors"
                     >
                        <Send className="w-5 h-5" />
                     </button>
                  </form>
               </div>
            )}
        </div>

      </main>

      {/* Error Toast */}
      {error && (
        <div className="fixed bottom-8 left-1/2 transform -translate-x-1/2 bg-red-500 text-white px-6 py-3 rounded-full shadow-lg text-sm font-medium animate-bounce z-50">
            {error}
        </div>
      )}
    </div>
  );
};

export default App;