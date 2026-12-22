import unittest

from emolabel2.selector.dialogue import propose
from emolabel2.selector.shot_retry import Evidence
from emolabel2.av_worker import associate, track_verdict, speech_windows, stable_voice
from emolabel2.screening import av_flags


class DialogueTests(unittest.TestCase):
    def windows(self, voice=((1000,3900),), cuts=(), fades=(), occupied=(), protected=()):
        words=[(600,2250,'지금'),(2250,3880,'갑니다')]
        data=Evidence(voice,cuts,5200,tuple((*w,0) for w in words),protected)
        return propose(data,[words,words],fades,occupied)

    def test_silent_overhang_deduplicated(self):
        w,=self.windows()
        self.assertTrue(w.adjusted)
        self.assertTrue(600<w.start<1000 and w.end>3900)
        self.assertTrue(3000<=w.end-w.start<=12000)

    def test_continuous_speech_across_one_camera_cut(self):
        w,=self.windows(cuts=(2450,))
        self.assertTrue(w.cut)
        self.assertFalse(self.windows(cuts=(2450,),fades=(2450,)))
        self.assertFalse(self.windows(cuts=(1600,2450)))
        self.assertFalse(self.windows(voice=((950,2140),(2330,3900)),cuts=(2240,)))

    def test_separate_turns_and_existing_clips(self):
        self.assertFalse(self.windows(voice=((950,1980),(2650,3900))))
        self.assertFalse(self.windows(occupied=((1200,4000),)))
        self.assertFalse(self.windows(protected=((3500,4600),)))

    def test_independent_short_voice_windows(self):
        width,windows=speech_windows(3000,[(685,2985)])
        self.assertEqual(width,1150)
        self.assertLessEqual(windows[0][0]+width,windows[-1][0])
        vec=[(s+width//2,[1,0]) for s,_ in windows]
        self.assertEqual(stable_voice(vec,{},width)[0],'consistent')
        vec[1]=(vec[1][0],[0,1])
        self.assertEqual(stable_voice(vec,{},width)[0],'unclear')

    def test_face_order_reverses_and_two_people_visible(self):
        tracks=[{'box':(x,0,100,100),'time':0} for x in (0,200)]
        self.assertEqual(associate(tracks,[(201,0,100,100),(1,0,100,100)],.1),[1,0])
        result=track_verdict(['little_mouth_motion','motion_support'],18)
        self.assertEqual(av_flags({'vision':result,'voice':'consistent'}),[])
        self.assertTrue(av_flags({'vision':result,'voice':'multiple'}))
        self.assertTrue(av_flags({'vision':result,'voice':'overlap'}))
        self.assertNotEqual(track_verdict(['motion_support']*2,18),'motion_support')
        self.assertNotEqual(track_verdict(['sync_unclear']*2,18),'motion_support')


class SpeakerEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.av=dict(engine='speechbrain-ecapa',voice='insufficient',vision='multi_unresolved',
                     visual_metrics={'dominant_mouth':True,'multiple_frames':20},
                     voice_metrics={'anchored_similarity':[.45,.62,.65]},speech_ms=2200)

    def test_two_faces_one_continuous_speaker(self):
        from emolabel2.av_worker import speaker_support
        from emolabel2.screening import reasons
        self.av['single_voice_support']=speaker_support(self.av)
        self.assertFalse(reasons(self.av,.62,'여기 있어요',False,'off'))
        self.assertTrue(reasons(self.av,.62,'여기 있어요',True,'off'))
        self.assertTrue(reasons(self.av,.4,'여기 있어요',False,'off'))
        self.assertTrue(reasons(self.av,.9,'',False,'off'))

    def test_never_override_change_or_overlap(self):
        from emolabel2.av_worker import speaker_support
        for voice in ('overlap','multiple','invalid','unavailable'):
            self.assertFalse(speaker_support(dict(self.av,voice=voice)))
        for vision in ('no_clear_face','multiple_motion','track_changed','failed'):
            self.assertFalse(speaker_support(dict(self.av,vision=vision)))
        self.assertFalse(speaker_support(dict(self.av,turns=[1200])))
        for key,value in [('interior_conflict',True),('max_distance',.7),
                          ('anchored_similarity',[.8,.2,.9]),('anchored_similarity',[.3,.9,.9])]:
            self.assertFalse(speaker_support(dict(self.av,voice_metrics=dict(self.av['voice_metrics'],**{key:value}))))

    def test_competing_face_blocks_secondary_support(self):
        from emolabel2.av_worker import dominant_mouth
        track=('sync_unclear',dict(speech_frames=24,measured_frames=22,mouth_median=3,
                                  energy=dict(near=.5,rotated=.35,control=.25,halves=[.4,.3])))
        self.assertTrue(dominant_mouth([track,('little_mouth_motion',dict(measured_frames=21,active_fraction=.1))]))
        self.assertFalse(dominant_mouth([track,track]))
        self.assertFalse(dominant_mouth([track,('visibility_unclear',dict(measured_frames=9,active_fraction=.7))]))

    def test_anchored_comparison_does_not_join_separate_turns(self):
        from emolabel2.av_worker import anchored_support
        stats={}
        audio=range(48000)
        anchored_support(audio,[(0,1100),(1700,3000)],lambda _:self.fail('stitched'),stats)
        self.assertFalse(stats)
        parts=[]
        anchored_support(audio,[(0,1300),(1510,3000)],lambda x:parts.append(x) or [1,0],stats)
        self.assertEqual(parts[0].stop,parts[1].start)
        self.assertEqual(stats['anchored_similarity'],[1,1,1])
