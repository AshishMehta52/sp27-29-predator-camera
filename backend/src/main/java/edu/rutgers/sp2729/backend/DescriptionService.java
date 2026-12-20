package edu.rutgers.sp2729.backend;

import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.Locale;
import org.springframework.stereotype.Service;

/**
 * Builds the short text description sent to the farmer.
 * Simple template for now; later this can call a vision-language model.
 */
@Service
public class DescriptionService {
    private static final DateTimeFormatter TIME =
            DateTimeFormatter.ofPattern("h:mm a", Locale.US).withZone(ZoneId.of("America/New_York"));

    public String describe(DetectionEvent e) {
        String animal = e.label().substring(0, 1).toUpperCase() + e.label().substring(1);
        String text = String.format("%s detected by %s at %s (%d%% confidence)",
                animal, e.deviceId(), TIME.format(e.timestamp()), Math.round(e.confidence() * 100));
        if (Boolean.TRUE.equals(e.deterrentTriggered())) {
            text += "; deterrent activated";
        }
        return text + ".";
    }
}
