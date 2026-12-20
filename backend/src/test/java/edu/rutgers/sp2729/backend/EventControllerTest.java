package edu.rutgers.sp2729.backend;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
class EventControllerTest {
    @Autowired MockMvc mvc;

    @Test
    void postThenList() throws Exception {
        String body = """
            {"deviceId":"camera-01","timestamp":"2027-01-15T07:14:07Z",
             "label":"coyote","confidence":0.91,"deterrentTriggered":true}
            """;
        mvc.perform(post("/api/events").contentType(MediaType.APPLICATION_JSON).content(body))
           .andExpect(status().isCreated())
           .andExpect(jsonPath("$.id").value(1))
           .andExpect(jsonPath("$.description").value(
               "Coyote detected by camera-01 at 2:14 AM (91% confidence); deterrent activated."));
        mvc.perform(get("/api/events"))
           .andExpect(status().isOk())
           .andExpect(jsonPath("$[0].label").value("coyote"));
    }

    @Test
    void rejectsMissingFields() throws Exception {
        mvc.perform(post("/api/events").contentType(MediaType.APPLICATION_JSON).content("{\"label\":\"coyote\"}"))
           .andExpect(status().isBadRequest());
    }
}
