from .text_service import analyze_text
def fuse_modalities(text=None,image_result=None,audio_result=None,video_result=None):
    parts=[]; tr=None
    if text:tr=analyze_text(text);parts.append('text')
    if image_result:parts.append('image')
    if audio_result:parts.append('audio')
    if video_result:parts.append('video')
    sentiments=[]
    if tr:sentiments.append(tr['sentiment'])
    if audio_result and audio_result.get('transcript'):sentiments.append(analyze_text(audio_result['transcript'])['sentiment'])
    combined='Positive' if sentiments.count('Positive')>max(sentiments.count('Negative'),sentiments.count('Neutral')) else 'Negative' if sentiments.count('Negative')>sentiments.count('Neutral') else 'Neutral'
    alignment=[{'time':e['time'],'visual_event':e['description']} for e in (video_result or {}).get('events',[])[:10]]
    return {'modalities_used':parts,'text':tr,'image':image_result,'audio':audio_result,'video':video_result,'fusion':{'combined_sentiment':combined,'temporal_alignment':alignment,'note':'Engineering-level multimodal aggregation; not a claim about a person’s true emotional state.'}}
