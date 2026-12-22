"""Synthetic checks. No videos, downloads, optional engines or real labels needed."""
import random
import unittest

from emolabel2.av_worker import (
    _FaceTrack, _diarization_turns, _eye_transform, _missed_speech,
    _synchrony, _voice_window, stable_voice, synchrony,
)


class FaceSignalTests(unittest.TestCase):
    def test_eye_registration_preserves_mouth_movement(self):
        def face(mouth_y, offset=0):
            return [0]*4 + [20+offset,20,60+offset,20,40+offset,35,
                            30+offset,mouth_y,50+offset,mouth_y]

        first, lip = _eye_transform(face(60))
        moved, other = _eye_transform(face(66))
        self.assertEqual(first,moved)
        self.assertEqual(other[1]-lip[1],6)
        self.assertEqual(_eye_transform(face(60,offset=15))[1],lip)
        self.assertIsNone(_eye_transform([0]*14))

    def test_silent_cut_and_isolated_outliers_do_not_confirm_motion(self):
        track=_FaceTrack()
        first=(0,0,80,80)
        other=(130,0,80,80)
        self.assertEqual(track.observe(True,1,first),'measure')
        self.assertIsNone(track.observe(True,1,other))
        self.assertIsNone(track.observe(True,0,None))
        self.assertIsNone(track.observe(True,1,other))
        self.assertIsNone(track.observe(False,1,other))
        self.assertIsNone(track.observe(True,1,other))
        self.assertEqual(track.observe(True,1,other),'track_changed')

    def test_two_isolated_face_detections_do_not_form_a_track(self):
        track=_FaceTrack()
        self.assertIsNone(track.observe(True,2,None))
        self.assertIsNone(track.observe(False,2,None))
        self.assertIsNone(track.observe(True,2,None))
        self.assertEqual(track.observe(True,2,None),'multiple_faces')

    def test_correlation_requires_support_at_control_offsets(self):
        samples=[(3+i%7,3+i%7) for i in range(180)]
        active=[i%11==0 for i in range(180)]
        self.assertEqual(synchrony(samples,active),'sync_unclear')

    def test_non_speech_has_no_influence_on_control_or_energy_change(self):
        rng=random.Random(225)
        energy=[rng.uniform(2,10) for _ in range(100)]
        active=[i%8!=0 for i in range(100)]
        a,b={},{}
        synchrony(list(zip(energy,energy)),active,a)
        changed=[(x,x if speaking else 1e6) for x,speaking in zip(energy,active)]
        synchrony(changed,active,b)
        self.assertEqual(a,b)
        self.assertEqual(a['energy']['near'],1.)

    def test_misaligned_timestamps_cannot_confirm_sync(self):
        rng=random.Random(14)
        samples=[(x,x) for x in (rng.uniform(2,10) for _ in range(40))]
        self.assertEqual(synchrony(samples),'motion_support')
        times=[i/10 for i in range(40)]
        times[21]=times[20]
        self.assertEqual(_synchrony(samples,[True]*40,times,{}),'sync_unclear')


class VoiceSignalTests(unittest.TestCase):
    def test_conflicting_middle_of_short_clip_requires_review(self):
        stats={}
        sequence=[(0,[1,0]),(500,[0,1]),(1000,[0,1]),(1500,[1,0])]
        self.assertEqual(stable_voice(sequence,stats),('unclear',[]))
        self.assertTrue(stats['interior_conflict'])
        self.assertEqual(stats['independent_pairs'],1)

    def test_same_voice_at_both_edges_and_interior(self):
        self.assertEqual(stable_voice([(i*500,[1,0]) for i in range(4)],{}),
                         ('consistent',[]))

    def test_do_not_mix_short_utterances_across_a_pause(self):
        self.assertEqual(_voice_window(0,[(0,700),(900,1500)]),[])
        self.assertEqual(_voice_window(0,[(0,900),(1100,1500)]),[(0,900)])
        self.assertEqual(_voice_window(0,[(0,600),(680,1500)]),[(0,600),(680,1500)])

    def test_unmeasured_speech_in_the_middle(self):
        spans=[(0,1500),(1800,2200),(2500,4000)]
        used=[(0,1000),(500,1500),(2500,4000)]
        self.assertEqual(_missed_speech(spans,used),400)
        self.assertEqual(_missed_speech(spans,used+[(1800,2200)]),0)

    def test_nested_speaker_overlap(self):
        spans=[(0,5000,'a'),(200,900,'a'),(3000,3600,'b')]
        self.assertEqual(_diarization_turns(spans),('overlap',[]))
        self.assertEqual(_diarization_turns([(0,5000,'a'),(5300,6000,'b')]),
                         ('multiple',[5150]))
        self.assertEqual(_diarization_turns([]),('insufficient',[]))


class CrossSignalControls(unittest.TestCase):
    def test_wrong_lag_not_rescued_by_other_feature(self):
        rng=random.Random(0)
        energy=[rng.uniform(1,9) for _ in range(30)]
        diagnostics={}
        label=synchrony(list(zip(energy[5:]+energy[:5],energy)),diagnostics=diagnostics)
        self.assertEqual(label,'sync_unclear')
        self.assertEqual(diagnostics['energy']['control'],1.)
        self.assertLess(diagnostics['margin'],0)

    def test_periodic_motion_cannot_establish_sync(self):
        periodic=[2,8,3,5,9,2,5,9]*6
        self.assertEqual(synchrony(list(zip(periodic,periodic))),'sync_unclear')

    def test_nonperiodic_genuine_offset_has_support(self):
        rng=random.Random(4714)
        energy=[rng.uniform(2,12) for _ in range(50)]
        stats={}
        result=synchrony(list(zip([0]+energy[:-1],energy)),diagnostics=stats)
        self.assertEqual(result,'motion_support')
        self.assertEqual(stats['energy']['offset_ms'],-100)
